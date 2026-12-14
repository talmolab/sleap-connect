"""A small in-process stand-in for the sleap-codes mailbox, for tests.

Same HTTP API as talmolab/sleap-connect-server ``codes/`` (one claim per
nameplate, peer-only reads with long-polling, close reasons, expiry), without
rate limiting or caps. The real service has its own tests; set
``SLEAP_CODES_TEST_URL`` to run `test_short_code.py`'s flows against a real
one on localhost instead.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from aiohttp import web


@dataclass
class _Session:
    nameplate: int
    maker: str
    expires_at: float
    claimer: Optional[str] = None
    closed: Optional[str] = None
    msgs: Dict[str, List[str]] = field(
        default_factory=lambda: {"maker": [], "claimer": []}
    )
    event: asyncio.Event = field(default_factory=asyncio.Event)

    def notify(self) -> None:
        ev, self.event = self.event, asyncio.Event()
        ev.set()


class FakeCodesService:
    def __init__(self) -> None:
        self.sessions: Dict[str, _Session] = {}
        self.plates: Dict[int, str] = {}
        self.claims = 0
        self.force_status: Optional[int] = None
        self.stopping = False
        self._next_plate = 1
        self.runner: Optional[web.AppRunner] = None
        self.url = ""

    def _expire(self) -> None:
        now = time.monotonic()
        for sid, s in self.sessions.items():
            if s.closed is None and now >= s.expires_at:
                s.closed = "expired"
                self.plates.pop(s.nameplate, None)
                s.notify()

    def _auth(self, request: web.Request):
        self._expire()
        s = self.sessions.get(request.match_info["sid"])
        if s is None:
            raise web.HTTPNotFound()
        token = request.headers.get("Authorization", "")[7:]
        if token == s.maker:
            return s, "maker"
        if s.claimer and token == s.claimer:
            return s, "claimer"
        raise web.HTTPForbidden()

    @web.middleware
    async def _forced(self, request, handler):
        if self.force_status is not None:
            return web.json_response(
                {"error": "forced", "message": "forced"}, status=self.force_status
            )
        return await handler(request)

    async def allocate(self, request: web.Request) -> web.Response:
        self._expire()
        body = await request.json() if request.can_read_body else {}
        ttl = float(body.get("ttl", 300))
        # Never reuse a number (the real service picks at random from 1-999),
        # so an old code can't land on a newer one in tests.
        n = self._next_plate
        self._next_plate += 1
        sid = secrets.token_urlsafe(8)
        s = _Session(n, secrets.token_urlsafe(16), time.monotonic() + ttl)
        self.sessions[sid] = s
        self.plates[n] = sid
        return web.json_response(
            {"nameplate": n, "session": sid, "token": s.maker, "expires_in": ttl},
            status=201,
        )

    async def claim(self, request: web.Request) -> web.Response:
        self._expire()
        self.claims += 1
        sid = self.plates.pop(int(request.match_info["n"]), None)
        if sid is None:
            return web.json_response(
                {"error": "no_such_code", "message": "gone"}, status=404
            )
        s = self.sessions[sid]
        s.claimer = secrets.token_urlsafe(16)
        s.expires_at = time.monotonic() + 120
        s.notify()
        return web.json_response({"session": sid, "token": s.claimer})

    async def post(self, request: web.Request) -> web.Response:
        s, side = self._auth(request)
        if s.closed:
            return web.json_response(
                {"error": "closed", "message": "closed"}, status=409
            )
        s.msgs[side].append((await request.json())["body"])
        s.notify()
        return web.json_response({"seq": len(s.msgs[side])}, status=201)

    async def read(self, request: web.Request) -> web.Response:
        s, side = self._auth(request)
        peer = "claimer" if side == "maker" else "maker"
        after = int(request.query.get("after", 0))
        deadline = time.monotonic() + min(float(request.query.get("wait", 0)), 25)
        while True:
            ev = s.event
            self._expire()
            out = [
                {"seq": i + 1, "body": b}
                for i, b in enumerate(s.msgs[peer])
                if i >= after
            ]
            left = deadline - time.monotonic()
            if out or s.closed or left <= 0 or self.stopping:
                break
            try:
                await asyncio.wait_for(ev.wait(), min(left, 0.1))
            except asyncio.TimeoutError:
                pass
        return web.json_response(
            {
                "messages": out,
                "claimed": s.claimer is not None,
                "closed": s.closed is not None,
                "reason": s.closed,
            }
        )

    async def close(self, request: web.Request) -> web.Response:
        s, _ = self._auth(request)
        if s.closed is None:
            s.closed = (await request.json()).get("reason", "cancelled")
            self.plates.pop(s.nameplate, None)
            s.notify()
        return web.Response(status=204)

    async def start(self) -> str:
        app = web.Application(middlewares=[self._forced])
        app.router.add_post("/v1/codes", self.allocate)
        app.router.add_post("/v1/codes/{n}/claim", self.claim)
        app.router.add_post("/v1/sessions/{sid}/messages", self.post)
        app.router.add_get("/v1/sessions/{sid}/messages", self.read)
        app.router.add_delete("/v1/sessions/{sid}", self.close)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        return self.url

    async def stop(self) -> None:
        self.stopping = True
        if self.runner is not None:
            await self.runner.cleanup()


def dumps(obj) -> str:
    return json.dumps(obj)
