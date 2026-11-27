"""Stdlib HTTP server and session manager for The Nos web UI."""

from __future__ import annotations

from collections import OrderedDict
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse
import uuid

from thenos.cards.catalog import CARD_REGISTRY
from thenos.game import PLAYER_COUNT
from thenos.ui.session import (
    AI_PRESETS,
    GameSession,
    InvalidActionError,
    StalePromptError,
)

_INDEX_HTML_PATH = Path(__file__).resolve().parent / "index.html"
_MAX_BODY_BYTES = 1_048_576


class SessionManager:
    """Thread-safe registry of active GameSession instances."""

    def __init__(self, max_sessions: int = 16) -> None:
        self._max_sessions = max_sessions
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, GameSession] = OrderedDict()

    def register_session(self, session: GameSession) -> str:
        session_id = uuid.uuid4().hex
        evicted: list[GameSession] = []
        with self._lock:
            self._sessions[session_id] = session
            while len(self._sessions) > self._max_sessions:
                _, old_session = self._sessions.popitem(last=False)
                evicted.append(old_session)
        for old in evicted:
            old.abort()
        return session_id

    def create_session(self, **kwargs: Any) -> tuple[str, GameSession]:
        session = GameSession(**kwargs)
        session_id = self.register_session(session)
        return session_id, session

    def get(self, session_id: str) -> GameSession | None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is not None:
                self._sessions.move_to_end(session_id)
            return session

    def abort(self, session_id: str) -> bool:
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            return False
        session.abort()
        return True

    def abort_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            session.abort()


class TheNosHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        *,
        manager: SessionManager | None = None,
    ) -> None:
        self.manager = manager if manager is not None else SessionManager()
        super().__init__(server_address, handler_class)

    def server_close(self) -> None:
        try:
            self.manager.abort_all()
        finally:
            super().server_close()


def _with_session_id(session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    out["session_id"] = session_id
    return out


class TheNosRequestHandler(BaseHTTPRequestHandler):
    """Serves the single-page UI and JSON game endpoints."""

    def __init__(
        self,
        *args: Any,
        quiet: bool = True,
        **kwargs: Any,
    ) -> None:
        self._quiet = quiet
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        if not self._quiet:
            super().log_message(format, *args)

    @property
    def manager(self) -> SessionManager:
        server = self.server
        assert isinstance(server, TheNosHTTPServer)
        return server.manager

    def _send_bytes(
        self,
        status: HTTPStatus,
        content_type: str,
        body: bytes,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: HTTPStatus, payload: Any) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def _read_json_object(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            raise InvalidActionError("Missing Content-Length header")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise InvalidActionError("Invalid Content-Length header") from exc
        if length < 0 or length > _MAX_BODY_BYTES:
            raise InvalidActionError("Request body size out of bounds")
        raw = self.rfile.read(length)
        if not raw:
            return {}
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InvalidActionError(f"Invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise InvalidActionError("JSON body must be an object")
        return data

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            if not _INDEX_HTML_PATH.is_file():
                self._send_json(
                    HTTPStatus.NOT_FOUND, {"error": "index.html not found"}
                )
                return
            self._send_bytes(
                HTTPStatus.OK,
                "text/html; charset=utf-8",
                _INDEX_HTML_PATH.read_bytes(),
            )
            return

        if parsed.path == "/api/config":
            self._send_json(
                HTTPStatus.OK,
                {
                    "ai_presets": [
                        {"id": key, "label": label}
                        for key, (label, _) in AI_PRESETS.items()
                    ],
                    "player_count": PLAYER_COUNT,
                    "card_count": len(CARD_REGISTRY),
                },
            )
            return

        if parsed.path == "/api/state":
            params = parse_qs(parsed.query)
            session_id = (params.get("session_id") or [""])[0]
            if not session_id:
                self._send_json(
                    HTTPStatus.BAD_REQUEST, {"error": "Missing session_id"}
                )
                return
            session = self.manager.get(session_id)
            if session is None:
                self._send_json(
                    HTTPStatus.NOT_FOUND, {"error": "Unknown session_id"}
                )
                return
            self._send_json(
                HTTPStatus.OK, _with_session_id(session_id, session.snapshot())
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            body = self._read_json_object()
        except InvalidActionError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if parsed.path == "/api/new":
            self._handle_new(body)
            return
        if parsed.path == "/api/action":
            self._handle_action(body)
            return
        if parsed.path == "/api/abort":
            self._handle_abort(body)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def _handle_new(self, body: dict[str, Any]) -> None:
        ai_preset = body.get("ai", "iridium")
        if not isinstance(ai_preset, str) or ai_preset not in AI_PRESETS:
            self._send_json(
                HTTPStatus.BAD_REQUEST, {"error": f"Invalid ai preset: {ai_preset!r}"}
            )
            return

        human_seat = body.get("human_seat", 0)
        if (
            not isinstance(human_seat, int)
            or isinstance(human_seat, bool)
            or not (0 <= human_seat < PLAYER_COUNT)
        ):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": f"human_seat must be 0..{PLAYER_COUNT - 1}"},
            )
            return

        characters = body.get("characters", False)
        if not isinstance(characters, bool):
            self._send_json(
                HTTPStatus.BAD_REQUEST, {"error": "characters must be a boolean"}
            )
            return

        daily_conditions = body.get("daily_conditions", False)
        if not isinstance(daily_conditions, bool):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "daily_conditions must be a boolean"},
            )
            return

        seed = body.get("seed", None)
        if seed is not None and (
            not isinstance(seed, int) or isinstance(seed, bool)
        ):
            self._send_json(
                HTTPStatus.BAD_REQUEST, {"error": "seed must be an integer or null"}
            )
            return

        session_id, session = self.manager.create_session(
            ai_preset=ai_preset,
            human_seat=human_seat,
            characters=characters,
            daily_conditions=daily_conditions,
            seed=seed,
        )
        snap = session.wait_for_idle(timeout=0.5)
        self._send_json(HTTPStatus.OK, _with_session_id(session_id, snap))

    def _handle_action(self, body: dict[str, Any]) -> None:
        session_id = body.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            self._send_json(
                HTTPStatus.BAD_REQUEST, {"error": "Missing or invalid session_id"}
            )
            return

        prompt_id = body.get("prompt_id")
        if not isinstance(prompt_id, int) or isinstance(prompt_id, bool):
            self._send_json(
                HTTPStatus.BAD_REQUEST, {"error": "Missing or invalid prompt_id"}
            )
            return

        if "choice" not in body:
            self._send_json(
                HTTPStatus.BAD_REQUEST, {"error": "Missing choice"}
            )
            return

        session = self.manager.get(session_id)
        if session is None:
            self._send_json(
                HTTPStatus.NOT_FOUND, {"error": "Unknown session_id"}
            )
            return

        try:
            snap = session.submit_action(prompt_id, body["choice"])
        except StalePromptError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
            return
        except InvalidActionError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        self._send_json(HTTPStatus.OK, _with_session_id(session_id, snap))

    def _handle_abort(self, body: dict[str, Any]) -> None:
        session_id = body.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            self._send_json(
                HTTPStatus.BAD_REQUEST, {"error": "Missing or invalid session_id"}
            )
            return
        aborted = self.manager.abort(session_id)
        if not aborted:
            self._send_json(
                HTTPStatus.NOT_FOUND, {"error": "Unknown session_id"}
            )
            return
        self._send_json(HTTPStatus.OK, {"aborted": True})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    quiet: bool = True,
    manager: SessionManager | None = None,
) -> TheNosHTTPServer:
    """Create a configured ThreadingHTTPServer for The Nos UI."""
    handler = partial(TheNosRequestHandler, quiet=quiet)
    return TheNosHTTPServer((host, port), handler, manager=manager)
