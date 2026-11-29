from fastapi import Depends, FastAPI

from citerag.api.deps import require_api_key

from citerag.api.routes import ask, documents, health
from citerag.core.config import get_settings
from citerag.core.logging import setup_logging
from citerag.observability.middleware import add_request_logging

setup_logging(get_settings().log_level)

app = FastAPI(title="CiteRAG", version="0.1.0")
add_request_logging(app)
app.include_router(health.router)
protected = [Depends(require_api_key)]
app.include_router(ask.router, dependencies=protected)
app.include_router(documents.router, dependencies=protected)
