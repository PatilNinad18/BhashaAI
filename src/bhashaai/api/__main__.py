"""Single-process local API launcher and graceful file-based shutdown signal."""

import asyncio
import json
import os
from contextlib import suppress
from uuid import uuid4

import uvicorn

from .app import create_app
from .settings import ROOT, Settings


async def _serve(settings, stop_file):
    server = uvicorn.Server(uvicorn.Config(create_app(settings), host=settings.host, port=settings.port,
                                     workers=1, reload=False, access_log=False, log_level="info",
                                     timeout_graceful_shutdown=30, proxy_headers=False))

    async def watch_stop():
        while not server.should_exit:
            if stop_file.exists():
                server.should_exit = True
                return
            await asyncio.sleep(0.25)

    watcher = asyncio.create_task(watch_stop())
    try:
        await server.serve()
    finally:
        watcher.cancel()
        with suppress(asyncio.CancelledError):
            await watcher


def main():
    settings = Settings.from_env()
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    control = cache / "api-control.json"
    token = uuid4().hex
    stop_file = cache / f"api-stop-{token}"
    # Exclusive creation prevents competing launcher instances from overwriting the shutdown identity.
    try:
        with control.open("x", encoding="utf-8") as stream:
            json.dump({"pid": os.getpid(), "token": token, "host": settings.host, "port": settings.port,
                       "experimental_enabled": settings.experimental_enabled}, stream)
    except FileExistsError:
        raise SystemExit("An API control file already exists. Run scripts/stop_backend.ps1 and wait for shutdown before restarting. Configuration changes require a new server process.")
    try:
        print(f"Experimental modes: {'enabled' if settings.experimental_enabled else 'disabled'} "
              "(request-level opt-in required).", flush=True)
        asyncio.run(_serve(settings, stop_file))
    finally:
        stop_file.unlink(missing_ok=True)
        control.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
