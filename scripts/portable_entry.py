"""Entry point for the single-file Windows build."""

from multiprocessing import freeze_support

if __name__ == "__main__":
    freeze_support()
    from mosaibeads.cli import main

    raise SystemExit(main())
