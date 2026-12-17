from fastapi import FastAPI

from .. import __version__


def create_app() -> FastAPI:
    app = FastAPI(title="brain-core", version=__version__)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    return app
