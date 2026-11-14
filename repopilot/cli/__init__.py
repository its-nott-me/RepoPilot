"""RepoPilot CLI package."""

__all__ = ["app"]


def __getattr__(name):
    """Load the Typer application lazily to support ``python -m`` cleanly."""
    if name == "app":
        from repopilot.cli.main import app
        return app
    raise AttributeError(name)
