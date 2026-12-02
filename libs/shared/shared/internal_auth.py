"""ASGI middleware that makes internal services accept only gateway traffic (shared library).

Each backend service is reachable on its own port, so anyone who can reach that port
could skip the gateway and forge ``x-user-id``. This middleware closes that gap with
a shared secret: the gateway adds ``x-internal-secret`` to every upstream request
(see ``get_internal_secret``) and each service rejects HTTP requests without it.

Add it in every internal service's ``main.py`` (NOT in the gateway)::

    app.add_middleware(GatewaySecretMiddleware)

Behaviour:

- ``INTERNAL_SERVICE_SECRET`` unset/empty: everything passes and ONE warning is logged
  at startup, so local setups keep working without extra configuration.
- Secret set: HTTP requests need a matching ``x-internal-secret`` header, otherwise
  they get ``401 {"detail": "Not authenticated"}`` and the app is never called.
  ``/health`` and ``/`` stay open for container health checks.
- WebSocket and lifespan scopes pass through: the chat WebSocket verifies its own JWT
  and the browser connects to it directly, so it cannot carry the secret.

Pure ASGI (like ``request_logging.py``), so streaming responses are unaffected.
The secret is never logged.
"""

from __future__ import annotations

import hmac
import os
from typing import Any, Awaitable, Callable, MutableMapping

from shared.logger import get_logger

# Minimal ASGI type aliases (kept local so the shared lib needs no extra dependency).
Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

logger = get_logger("internal-auth")

#: Header the gateway sets on every upstream request.
INTERNAL_SECRET_HEADER = "x-internal-secret"
#: Environment variable holding the shared secret (same value in gateway and services).
INTERNAL_SECRET_ENV = "INTERNAL_SERVICE_SECRET"

# Paths reachable without the secret (container/orchestrator health probes).
_OPEN_PATHS = frozenset({"/health", "/"})


def get_internal_secret() -> str | None:
    """Return the configured internal secret, or None when unset/empty.

    Returns:
        The value of ``INTERNAL_SERVICE_SECRET`` or None if authentication is off.
    """
    return os.getenv(INTERNAL_SECRET_ENV, "").strip() or None


class GatewaySecretMiddleware:
    """Reject HTTP requests that do not carry the gateway's shared secret."""

    def __init__(self, app: ASGIApp) -> None:
        """Wrap ``app`` and read the secret once.

        The secret is read at construction (app build time), not per request, so the
        startup warning is logged exactly once per service process.

        Args:
            app: The ASGI app to wrap.
        """
        self.app = app
        secret = get_internal_secret()
        # Bytes up front: hmac.compare_digest on bytes avoids str/encoding pitfalls.
        self._secret = secret.encode("utf-8") if secret else None
        if self._secret is None:
            # Warn only, never fail: local development runs without the secret.
            # The secret value itself is never logged.
            logger.warning(
                "%s is not set: direct calls to this service are NOT authenticated",
                INTERNAL_SECRET_ENV,
            )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Handle one ASGI call: check the secret for HTTP, pass other scopes through.

        Args:
            scope: ASGI connection scope.
            receive: ASGI receive callable.
            send: ASGI send callable; used to send the 401 when the secret is wrong.
        """
        # WebSocket and lifespan scopes are not checked: the chat WebSocket is reached
        # directly by the browser, which cannot send the gateway secret, and it verifies
        # its own JWT instead.
        if (
            self._secret is None
            or scope["type"] != "http"
            or scope.get("path", "") in _OPEN_PATHS
        ):
            await self.app(scope, receive, send)
            return

        supplied = b""
        for name, value in scope.get("headers", []):
            if name.lower() == INTERNAL_SECRET_HEADER.encode("latin-1"):
                supplied = value
                break

        # Constant-time comparison so response timing does not leak the secret.
        if not hmac.compare_digest(supplied, self._secret):
            body = b'{"detail":"Not authenticated"}'
            await send(
                {
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode("latin-1")),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})
            return

        await self.app(scope, receive, send)


__all__ = [
    "GatewaySecretMiddleware",
    "INTERNAL_SECRET_HEADER",
    "INTERNAL_SECRET_ENV",
    "get_internal_secret",
]
