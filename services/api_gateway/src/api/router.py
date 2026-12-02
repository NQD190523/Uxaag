"""Gateway route table (router layer).

Defines a catch-all route that picks the upstream service from the first path
segment and hands the request to ``proxy_request``. Authentication is done in
the proxy, not here.
"""

from urllib.parse import unquote

from fastapi import APIRouter, HTTPException, Request
from api.proxy import proxy_request
from core.security import require_auth
from core.config import SERVICES
from shared.logger import get_logger

logger = get_logger("api-gateway")

router = APIRouter()


@router.api_route("/{service:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
async def gateway_router(request: Request, service: str):
    """
    Generic gateway route.

    - First path segment after leading slash is treated as the service name.
    - Remaining path is forwarded to the configured upstream service.

    Example:
      /auth/register  -> service_name = "auth"

    Auth: decided per service by the ``protected`` flag in ``services.yaml``
    (enforced in ``proxy_request``). Methods: GET, POST, PUT, DELETE, PATCH.

    NOTE: the segment is matched against the keys of ``SERVICES``, not against each
    entry's ``prefix``, so the key and the prefix must agree.

    Args:
        request: Incoming request.
        service: The full path after the leading slash (FastAPI ``path`` parameter).

    Returns:
        The proxied upstream response.

    Raises:
        HTTPException: 400 if any path segment is ``.`` or ``..`` (also encoded);
            404 if the first segment is not a configured service.
    """
    # SECURITY: refuse dot segments before routing. The gateway strips the prefix and
    # forwards the path as-is, so ``/auth/../user/x`` (or ``/auth%2f..%2fuser/x``, which
    # Starlette decodes to the same thing) could make the upstream normalise it into
    # another service's route and dodge the ``protected`` flag chosen for ``auth``.
    # The path is checked as decoded once (by uvicorn) AND decoded once more, then split
    # again, so double encoding a later hop might decode is caught too: ``%252e%252e``
    # and ``..%252f..%252fuser`` (encoded slash) both become ``..`` segments here.
    segments = service.split("/") + unquote(service).split("/")
    if any(segment in (".", "..") for segment in segments):
        raise HTTPException(status_code=400, detail="Invalid path")

    # Normalize and split path
    path_str = service.lstrip("/")
    parts = path_str.split("/", 1)
    service_name = parts[0] if parts else ""

    logger.debug("Routing request: service=%s", service_name)

    if service_name not in SERVICES:
        raise HTTPException(status_code=404, detail="Service not found or not configured.")

    return await proxy_request(request, service_name)