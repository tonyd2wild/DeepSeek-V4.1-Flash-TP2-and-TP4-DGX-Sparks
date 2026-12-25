#!/usr/bin/env python3
"""Front door for ds41-fast on :8000 (stdlib only).

ds41-serve binds 127.0.0.1 only, demands a loopback Host header and lists one model id. This relay:
  - listens on 0.0.0.0:PORT and forwards to 127.0.0.1:UPSTREAM with Host: localhost
  - lists the ids our agents use on /v1/models
  - keeps the old lane's default: thinking OFF unless the caller asks for it
  - relays the answer byte for byte as it streams; if the caller hangs up, the upstream request is closed too
Usage: front_door.py [PORT] [UPSTREAM_PORT]
"""
import asyncio, json, sys, time

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
UP = int(sys.argv[2]) if len(sys.argv) > 2 else 8199
IDS = ["deepseek-v4.1-flash", "glm-5.3-flash", "DeepSeek-V4.1-Flash-1214", "deepseek-v4.1-flash-1214"]
MAX_BODY = 32 * 1024 * 1024
DROP = {"host", "connection", "content-length", "transfer-encoding", "expect", "keep-alive", "proxy-connection"}


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def reply(status, obj):
    b = json.dumps(obj).encode()
    return (f"HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {len(b)}\r\n"
            f"Connection: close\r\n\r\n").encode() + b


async def read_body(r, h):
    if "chunked" in h.get("transfer-encoding", "").lower():
        out = bytearray()
        while True:
            n = int((await r.readline()).split(b";")[0].strip(), 16)
            if n == 0:
                while (await r.readline()).strip():
                    pass
                return bytes(out)
            if len(out) + n > MAX_BODY:
                raise ValueError("too large")
            out += await r.readexactly(n)
            await r.readexactly(2)
    n = int(h.get("content-length") or 0)
    if n < 0 or n > MAX_BODY:
        raise ValueError("too large")
    return await r.readexactly(n) if n else b""


def fix_chat(body):
    """Thinking stays off unless asked for, like the lane this replaces."""
    try:
        d = json.loads(body)
    except ValueError:
        return body
    if not isinstance(d, dict):
        return body
    kw = d.get("chat_template_kwargs")
    kw = kw if isinstance(kw, dict) else {}
    flags = [d.get("enable_thinking"), d.get("thinking"), kw.get("enable_thinking"), kw.get("thinking")]
    flags = [(f.get("type") != "disabled") if isinstance(f, dict) else f for f in flags]
    flags = [f for f in flags if isinstance(f, bool)]
    effort = d.get("reasoning_effort")
    if effort is None:
        effort = kw.get("reasoning_effort")
    if False in flags or (effort is None and True not in flags):
        effort = "none"
    if effort is not None:
        d["reasoning_effort"] = effort
    if isinstance(d.get("thinking"), dict):
        d.pop("thinking")
    return json.dumps(d, ensure_ascii=False).encode()


async def handle(r, w):
    peer = (w.get_extra_info("peername") or ["?"])[0]
    uw = None
    line = "?"
    t0 = time.time()
    status = "-"
    try:
        head = await asyncio.wait_for(r.readuntil(b"\r\n\r\n"), 60)
        lines = head.decode("latin-1").split("\r\n")
        line = lines[0]
        method, path, _ = line.split(" ", 2)
        hs = [l.split(":", 1) for l in lines[1:] if ":" in l]
        h = {k.strip().lower(): v.strip() for k, v in hs}
        if h.get("expect", "").lower() == "100-continue":
            w.write(b"HTTP/1.1 100 Continue\r\n\r\n")
            await w.drain()
        body = await asyncio.wait_for(read_body(r, h), 120)
        p = path.split("?")[0].rstrip("/")
        if p.endswith("/chat/completions"):
            body = fix_chat(body)
        try:
            ur, uw = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", UP, limit=1 << 20), 10)
        except (OSError, asyncio.TimeoutError):
            status = "503"
            w.write(reply("503 Service Unavailable", {"error": {"message": "engine is not up", "type": "server_error"}}))
            await w.drain()
            return
        out = [f"{method} {path} HTTP/1.1", "Host: localhost", "Connection: close", f"Content-Length: {len(body)}"]
        out += [f"{k.strip()}: {v.strip()}" for k, v in hs if k.strip().lower() not in DROP]
        uw.write(("\r\n".join(out) + "\r\n\r\n").encode("latin-1") + body)
        await uw.drain()
        if method == "GET" and p == "/v1/models":
            raw = await asyncio.wait_for(ur.read(), 15)
            status = raw[9:12].decode()
            if status == "200":
                m = json.loads(raw.split(b"\r\n\r\n", 1)[1])["data"][0]
                raw = reply("200 OK", {"object": "list", "data": [dict(m, id=i, created=int(t0)) for i in IDS]})
            w.write(raw)
            await w.drain()
            return
        gone = asyncio.ensure_future(r.read(1))      # returns when the caller hangs up
        try:
            while True:
                nxt = asyncio.ensure_future(ur.read(65536))
                await asyncio.wait({nxt, gone}, return_when=asyncio.FIRST_COMPLETED)
                if not nxt.done():
                    if gone.result() == b"":
                        nxt.cancel()
                        status += " caller-left"
                        return
                    gone = asyncio.ensure_future(asyncio.sleep(1e9))   # stray extra bytes: ignore them
                data = await nxt
                if not data:
                    return
                if status == "-":
                    status = data[9:12].decode("latin-1")
                w.write(data)
                await w.drain()
        finally:
            gone.cancel()
    except (asyncio.IncompleteReadError, ConnectionError, asyncio.TimeoutError):
        status += " dropped"
    except (ValueError, asyncio.LimitOverrunError) as e:
        status = "400"
        try:
            w.write(reply("400 Bad Request", {"error": {"message": f"bad request: {e}", "type": "invalid_request_error"}}))
            await w.drain()
        except ConnectionError:
            pass
    finally:
        for x in (uw, w):
            if x:
                x.close()
        if "/metrics" not in line and "/health" not in line and "GET /v1/models" not in line:
            log(peer, line[:80], status, f"{time.time() - t0:.1f}s")


async def main():
    s = await asyncio.start_server(handle, "0.0.0.0", PORT, limit=1 << 17, backlog=256)
    log(f"front door :{PORT} -> 127.0.0.1:{UP}")
    async with s:
        await s.serve_forever()


asyncio.run(main())
