"""Launch the local web UI for playing The Nos against 3 CPUs."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import os
import platform
import shutil
import subprocess
import webbrowser

from thenos.ui.server import create_server

_UNSAFE_CMD_CHARS = frozenset('&|^<>%"\'\r\n\t ')


def _is_wsl() -> bool:
    return bool(os.environ.get("WSL_DISTRO_NAME")) or (
        "microsoft" in platform.release().lower()
    )


def _open_browser(url: str) -> None:
    if _is_wsl():
        if not url.startswith(("http://", "https://")) or any(
            ch in _UNSAFE_CMD_CHARS for ch in url
        ):
            return
        cmd = shutil.which("cmd.exe")
        if cmd is None and os.path.exists("/mnt/c/Windows/System32/cmd.exe"):
            cmd = "/mnt/c/Windows/System32/cmd.exe"
        if cmd:
            try:
                subprocess.run(
                    [cmd, "/c", "start", "", url],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5.0,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                pass
        return
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run The Nos local web UI (1 human vs 3 CPUs)"
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="host interface to bind (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="TCP port to listen on (default: 8000)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="do not automatically open a web browser",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    server = create_server(host=args.host, port=args.port)
    bound_host, bound_port = server.server_address[:2]
    display_host = (
        "127.0.0.1" if bound_host in ("0.0.0.0", "::", "") else bound_host
    )
    url = f"http://{display_host}:{bound_port}/"
    print(f"The Nos UI running at {url}", flush=True)
    print(
        "Keep this terminal open while playing; press Ctrl+C to stop.",
        flush=True,
    )
    if not args.no_browser:
        _open_browser(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
