"""FastAPI + Jinja2 web UI and JSON API package for PyGrader."""

from pygrader.web.app import MaxBodySizeMiddleware, create_app

__all__ = ["MaxBodySizeMiddleware", "create_app"]
