"""HTTP surface: HTML (Jinja2 + HTMX) and JSON behind one auth layer.

The pure layers (render, vault, auth) must stay importable without FastAPI, so the app
factory is imported lazily.
"""


def create_app(*args, **kwargs):
    from .web import create_app as _create_app

    return _create_app(*args, **kwargs)
