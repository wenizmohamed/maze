"""Vercel Python Serverless ASGI entrypoint for Maze FastAPI backend."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from urllib.parse import parse_qsl, urlencode

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("VERCEL", "1")

from main import app  # noqa: E402


class VercelPathRestoreMiddleware:
    """Restore /api/* and /uploads/* paths from Vercel rewrite query parameters."""

    def __init__(self, asgi_app):
        self.asgi_app = asgi_app

    async def __call__(self, scope, receive, send):
        if scope.get("type") in ("http", "websocket"):
            qs_bytes = scope.get("query_string", b"")
            if qs_bytes:
                pairs = parse_qsl(qs_bytes.decode("latin-1"), keep_blank_values=True)
                vpath = None
                upath = None
                kept = []
                for k, v in pairs:
                    if k == "__vpath" and vpath is None:
                        vpath = v
                    elif k == "__upath" and upath is None:
                        upath = v
                    else:
                        kept.append((k, v))
                if vpath is not None:
                    scope = dict(
                        scope,
                        path=f"/api/{vpath.lstrip('/')}",
                        query_string=urlencode(kept, doseq=True).encode("latin-1"),
                    )
                elif upath is not None:
                    scope = dict(
                        scope,
                        path=f"/uploads/{upath.lstrip('/')}",
                        query_string=urlencode(kept, doseq=True).encode("latin-1"),
                    )
        await self.asgi_app(scope, receive, send)


app.add_middleware(VercelPathRestoreMiddleware)
