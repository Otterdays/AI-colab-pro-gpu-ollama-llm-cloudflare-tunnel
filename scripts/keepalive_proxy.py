#!/usr/bin/env python3
"""Keep-alive relay between a Cloudflare Quick Tunnel and Ollama (stdlib only).

Cloudflare cuts any request whose origin sends nothing for ~100 s (HTTP 524).
Ollama sends nothing while it processes a long prompt (a 100K-token prompt on a
T4 takes minutes), so long-context requests die. This relay answers generation
requests immediately with 200 + headers and sends harmless filler until Ollama's
first byte arrives, then streams Ollama's body through unchanged:

  * JSON / NDJSON responses: leading spaces (JSON parsers ignore whitespace)
  * SSE (OpenAI-style stream=true): ": keepalive" comment lines

Trade-off: the HTTP status is always 200 on generation routes; upstream errors
still arrive as Ollama's normal {"error": ...} JSON body.

Run in Colab:  python3 keepalive_proxy.py  (listens :11435 -> 127.0.0.1:11434)
"""

from __future__ import annotations

import http.client
import json
import os
import queue
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM_HOST = os.environ.get("UPSTREAM_HOST", "127.0.0.1")
UPSTREAM_PORT = int(os.environ.get("UPSTREAM_PORT", "11434"))
LISTEN_PORT = int(os.environ.get("LISTEN_PORT", "11435"))
KEEPALIVE_SECS = 15
GEN_PATHS = ("/api/chat", "/api/generate", "/v1/chat/completions", "/v1/completions", "/v1/responses")
HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "host", "content-length"}


class Relay(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quieter logs
        pass

    def _body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def _fwd_headers(self) -> dict:
        return {k: v for k, v in self.headers.items() if k.lower() not in HOP}

    def _chunk(self, data: bytes) -> None:
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def _passthrough(self, body: bytes) -> None:
        conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=3600)
        conn.request(self.command, self.path, body=body or None, headers=self._fwd_headers())
        resp = conn.getresponse()
        self.send_response(resp.status)
        for k, v in resp.getheaders():
            if k.lower() not in HOP:
                self.send_header(k, v)
        if self.command == "HEAD":
            self.send_header("Content-Length", "0")
            self.end_headers()
            conn.close()
            return
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        while True:
            data = resp.read1(65536)
            if not data:
                break
            self._chunk(data)
        self.wfile.write(b"0\r\n\r\n")
        conn.close()

    def _keepalive(self, body: bytes) -> None:
        try:
            req = json.loads(body or b"{}")
        except ValueError:
            req = {}
        openai = self.path.startswith("/v1/")
        stream = req.get("stream", not openai)  # Ollama native streams by default
        if openai and stream:
            ctype, filler = "text/event-stream", b": keepalive\n\n"
        elif stream:
            ctype, filler = "application/x-ndjson", b" "
        else:
            ctype, filler = "application/json", b" "

        q: queue.Queue = queue.Queue()
        up: dict = {}

        def worker() -> None:
            try:
                conn = up["conn"] = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=3600)
                conn.request("POST", self.path, body=body, headers=self._fwd_headers())
                resp = conn.getresponse()
                while True:
                    data = resp.read1(65536)
                    if not data:
                        break
                    q.put(data)
                conn.close()
            except Exception as exc:  # surface as Ollama-style error body
                q.put(json.dumps({"error": f"relay: {exc}"}).encode() + b"\n")
            q.put(None)

        threading.Thread(target=worker, daemon=True).start()
        try:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self._chunk(filler)
            while True:
                try:
                    data = q.get(timeout=KEEPALIVE_SECS)
                except queue.Empty:
                    self._chunk(filler)
                    continue
                if data is None:
                    break
                self._chunk(data)
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            # Client hung up: drop the upstream socket so Ollama cancels the job
            # instead of blocking the single slot with an orphaned prompt.
            conn = up.get("conn")
            if conn is not None and conn.sock is not None:
                try:
                    conn.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                conn.close()
            raise

    def _handle(self) -> None:
        body = self._body()
        try:
            if self.command == "POST" and self.path.split("?")[0] in GEN_PATHS:
                self._keepalive(body)
            else:
                self._passthrough(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    do_GET = do_POST = do_DELETE = do_HEAD = _handle


if __name__ == "__main__":
    print(f"keep-alive relay :{LISTEN_PORT} -> {UPSTREAM_HOST}:{UPSTREAM_PORT}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", LISTEN_PORT), Relay).serve_forever()
