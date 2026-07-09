"""Entry point so `uv run python -m app <cmd>` works."""

from app.main import main

if __name__ == "__main__":
    raise SystemExit(main())
