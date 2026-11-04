"""Stream responses over Server-Sent Events and handle disconnects (Q22).

Run:  uvicorn lab.serving.sse_app:app --reload
Try:  curl -N -X POST localhost:8000/chat -H 'content-type: application/json' -d '{"message":"How much is the buyer fee?"}'

What this demonstrates:
- SSE framing: `id:`, `event:`, `data:` lines, blank-line terminated. Proxies (nginx, Azure
  Front Door / App Gateway) must not buffer: send `X-Accel-Buffering: no`, `Cache-Control: no-cache`.
- Heartbeats (`: ping` comments) keep idle connections alive through load balancers.
- Disconnect detection: check `request.is_disconnected()` between chunks and STOP the upstream
  generation, otherwise you keep paying for tokens nobody reads.
- Resume: each event has an id; events are buffered per stream so a client reconnecting with
  `Last-Event-ID` gets the missed tail instead of a restart. (In production the buffer lives in
  Redis with a TTL, because the reconnect may land on a different replica.)
- Terminal events: always send `event: done` or `event: error` so the client knows it's over.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid

from fastapi import FastAPI, Header, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ..llm import get_llm

app = FastAPI()
llm = get_llm()
BUFFERS: dict[str, list[tuple[int, str, str]]] = {}  # stream_id -> [(event_id, event, data)]
FINISHED: dict[str, float] = {}
HEARTBEAT_S = 10


class ChatIn(BaseModel):
    message: str
    stream_id: str | None = None


def frame(eid: int, event: str, data: str) -> str:
    return f"id: {eid}\nevent: {event}\ndata: {json.dumps(data)}\n\n"


async def _generate(stream_id: str, message: str, request: Request, start_after: int):
    buf = BUFFERS.setdefault(stream_id, [])
    # 1) Replay anything the client missed (reconnect with Last-Event-ID).
    for eid, ev, data in buf:
        if eid > start_after:
            yield frame(eid, ev, data)
    if stream_id in FINISHED:
        return
    if buf:  # stream was mid-flight on a previous connection; in prod you'd attach to the live producer
        return
    yield frame(0, "meta", stream_id)
    last_beat = time.monotonic()
    eid = 0
    loop = asyncio.get_running_loop()
    it = iter(llm.stream([{"role": "user", "content": message}], tag="sse"))
    try:
        while True:
            if await request.is_disconnected():
                # Closing the sync iterator closes the HTTP stream to the model provider: stop paying.
                close = getattr(it, "close", None)
                if close:
                    close()
                return
            chunk = await loop.run_in_executor(None, next, it, None)
            if chunk is None:
                break
            eid += 1
            buf.append((eid, "token", chunk))
            yield frame(eid, "token", chunk)
            if time.monotonic() - last_beat > HEARTBEAT_S:
                yield ": ping\n\n"
                last_beat = time.monotonic()
        eid += 1
        buf.append((eid, "done", ""))
        FINISHED[stream_id] = time.time()
        yield frame(eid, "done", "")
    except Exception as e:  # surface errors as an event; the HTTP status is already 200
        eid += 1
        buf.append((eid, "error", str(e)))
        yield frame(eid, "error", str(e))


@app.post("/chat")
async def chat(body: ChatIn, request: Request, last_event_id: str | None = Header(default=None)):
    sid = body.stream_id or uuid.uuid4().hex
    start_after = int(last_event_id) if last_event_id and last_event_id.isdigit() else -1
    return StreamingResponse(
        _generate(sid, body.message, request, start_after),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )
