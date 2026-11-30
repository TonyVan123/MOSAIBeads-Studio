"""Console entry point for MOSAIBeads."""

import argparse
import socket
import sys
import webbrowser
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from threading import Timer
from typing import get_args

from PIL import Image

from .core import ConvertConfig, ImageType, convert_image
from .core.pipeline import BackgroundMode


def _find_free_port(host: str, start: int) -> int:
    if not 1 <= start <= 65535:
        raise ValueError("Port must be between 1 and 65535")

    addresses = socket.getaddrinfo(host, start, type=socket.SOCK_STREAM)
    last = min(start + 20, 65535)
    for port in range(start, last + 1):
        try:
            with ExitStack() as probes:
                for family, kind, protocol, _, address in addresses:
                    probe = probes.enter_context(socket.socket(family, kind, protocol))
                    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                        probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                    probe.bind((address[0], port, *address[2:]))
        except OSError:
            continue
        return port
    raise OSError(f"No available port on {host} in the range {start}-{last}")


def _serve(host: str, start_port: int, no_browser: bool) -> None:
    import uvicorn

    from .api.app import create_app

    port = _find_free_port(host, start_port)
    app = create_app()
    browser_timer = None
    if not no_browser:
        url_host = f"[{host}]" if ":" in host else host
        browser_timer = Timer(0.8, webbrowser.open, args=(f"http://{url_host}:{port}",))
        browser_timer.daemon = True
        browser_timer.start()
    try:
        uvicorn.run(app, host=host, port=port)
    finally:
        if browser_timer is not None:
            browser_timer.cancel()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mosaibeads")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Start the web application (default)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--no-browser", action="store_true")

    convert = commands.add_parser("convert", help="Convert an image to a bead preview PNG")
    convert.add_argument("input_path", type=Path)
    convert.add_argument("-o", "--output", type=Path, help="Default: <input stem>_preview.png")
    convert.add_argument("--width", type=int, default=48)
    convert.add_argument("--palette", default="mard-221")
    convert.add_argument("--max-colors", type=int, default=28)
    convert.add_argument("--type", choices=get_args(ImageType), default="auto")
    convert.add_argument("--bg-mode", choices=get_args(BackgroundMode), default="keep")

    args = list(sys.argv[1:] if argv is None else argv)
    if not args or (args[0].startswith("-") and args[0] not in ("-h", "--help")):
        args.insert(0, "serve")
    options = parser.parse_args(args)

    try:
        if options.command == "serve":
            _serve(options.host, options.port, options.no_browser)
        else:
            config = ConvertConfig(
                target_width=options.width,
                palette_id=options.palette,
                max_colors=options.max_colors,
                image_type=options.type,
                bg_mode=options.bg_mode,
            )
            pattern = convert_image(options.input_path, config)
            output = options.output or options.input_path.with_name(f"{options.input_path.stem}_preview.png")
            Image.fromarray(pattern.render_preview()).save(output, format="PNG")
            print(f"Saved {output}")
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
