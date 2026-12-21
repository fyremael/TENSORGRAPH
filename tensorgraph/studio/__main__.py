"""Allow running `python -m tensorgraph.studio`."""

from __future__ import annotations

import argparse

from .server import run_studio


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch TENSORGRAPH Studio live compiler workbench.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8780, help="Bind port (default: 8780)")
    args = parser.parse_args()
    run_studio(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
