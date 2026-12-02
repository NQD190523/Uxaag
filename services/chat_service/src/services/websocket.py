"""WebSocket connection registry (service layer): tracks sockets per room and
broadcasts text frames.

State is in-memory and per process; cross-worker delivery of chat-list updates is
handled by ``redis_client.run_room_pubsub_listener``, which sends them only to
members of the updated room (``services/room_list_fanout.py``).
"""

import asyncio
from typing import Dict, List, Optional, Set, Tuple

from fastapi import WebSocket

from shared.logger import get_logger

from core.limits import send_timeout_seconds

logger = get_logger("chat-service")

# Close codes for a socket dropped by the server: 1013 (try again later) for a send that
# timed out (slow reader), 1011 (internal error) for any other send failure.
_CLOSE_SLOW = 1013
_CLOSE_ERROR = 1011


async def _send_with_timeout(socket: WebSocket, message: str) -> bool:
    """Send one text frame, giving up after ``CHAT_WS_SEND_TIMEOUT_SECONDS``.

    Why: a client that stops reading fills its TCP buffer, and an unbounded ``send_text``
    would stall every other recipient of the broadcast. A failed socket is closed
    best-effort (bounded by the same timeout, errors ignored); the caller unregisters it.

    Args:
        socket: Target connection (already accepted).
        message: Serialized JSON text frame.

    Returns:
        True if the frame was sent; False if the send timed out or raised.
    """
    timeout = send_timeout_seconds()
    try:
        await asyncio.wait_for(socket.send_text(message), timeout=timeout)
        return True
    except Exception as e:
        slow = isinstance(e, asyncio.TimeoutError)
        logger.warning(
            "Socket send failed, dropping it reason=%s",
            "timeout" if slow else type(e).__name__,
        )
        try:
            await asyncio.wait_for(
                socket.close(code=_CLOSE_SLOW if slow else _CLOSE_ERROR),
                timeout=timeout,
            )
        except Exception:
            # Already closed, or the transport is gone: nothing more to tell the peer.
            pass
        return False


class WebSocketService:
    """Registry of live WebSocket connections keyed by room id."""

    def __init__(self):
        # room_id (normalized string) -> set of WebSockets
        self.active_connections: Dict[str, Set[WebSocket]] = {}
        # socket -> user id (string) of the authenticated user who opened it. Lets
        # cross-room updates go only to users allowed to see them (security review).
        self.socket_users: Dict[WebSocket, str] = {}

    def _room_key(self, room_id: str) -> str:
        """Normalize path param so all handlers use the same dict key."""
        return str(room_id).strip()

    async def connect(self, websocket: WebSocket, room_id: str, user_id: Optional[str] = None):
        """Register an already-accepted socket in the room.

        The router calls ``websocket.accept()`` before auth so rejections can send a
        close code; accepting twice would raise, so it is not done here.

        Args:
            websocket: The incoming connection (must already be accepted).
            room_id: Room id from the URL path.
            user_id: Authenticated user behind the socket. A socket registered without
                it never receives cross-room updates (``broadcast_to_users``).
        """
        key = self._room_key(room_id)

        if key not in self.active_connections:
            self.active_connections[key] = set()

        self.active_connections[key].add(websocket)
        if user_id is not None:
            self.socket_users[websocket] = str(user_id)
        logger.debug("Socket registered room_id=%s total=%d", key, len(self.active_connections[key]))

    def disconnect(self, websocket: WebSocket, room_id: str):
        """Unregister a socket; drop the room entry when its last socket leaves.

        Safe to call more than once for the same socket.
        """
        key = self._room_key(room_id)
        # A socket belongs to exactly one room, so its user entry goes with it.
        self.socket_users.pop(websocket, None)
        if key in self.active_connections:
            self.active_connections[key].discard(websocket)

            if not self.active_connections[key]:
                del self.active_connections[key]
                logger.debug("Room has no sockets left room_id=%s", key)
            else:
                logger.debug("Socket unregistered room_id=%s remaining=%d", key, len(self.active_connections[key]))

    async def broadcast(self, message: str, room_id: str):
        """Send a text frame to every socket in one room.

        Sockets that fail to send are removed from the registry. A room with no
        sockets is skipped with a warning.

        Args:
            message: Already-serialized JSON string (see ``ws_payloads``).
            room_id: Target room id.
        """
        key = self._room_key(room_id)
        if key not in self.active_connections:
            logger.debug("Broadcast skipped: no sockets room_id=%s", key)
            return

        # Copy first: the sends await, and other tasks may change the set meanwhile.
        connections = list(self.active_connections[key])
        # Concurrent sends: one slow socket delays only itself, not the others.
        results = await asyncio.gather(
            *(_send_with_timeout(connection, message) for connection in connections)
        )
        disconnected = [conn for conn, ok in zip(connections, results) if not ok]

        # Clean up dead connections
        for conn in disconnected:
            self.disconnect(conn, key)

        n = len(connections) - len(disconnected)
        logger.debug("Broadcast done room_id=%s delivered=%d", key, n)

    def has_connections(self) -> bool:
        """Return True if this process holds at least one open socket."""
        return bool(self.active_connections)

    async def close_user_in_room(self, user_id: str, room_id: str, code: int = 1008) -> int:
        """Close and unregister every socket of one user in one room (this worker only).

        Used when a user leaves a room, so their open socket stops receiving messages
        right away instead of at its next send. Only sockets held by this process are
        affected; sockets on other workers are not reachable from here, and their next
        message is refused by the per-message membership check.

        Close errors are ignored (the socket may already be gone); the socket is
        unregistered either way.

        Args:
            user_id: User whose sockets to close (compared as a string).
            room_id: Room the sockets are registered in.
            code: WebSocket close code to send (1008 = policy violation).

        Returns:
            Number of sockets closed and unregistered.
        """
        key = self._room_key(room_id)
        target = str(user_id)
        # Snapshot first: awaiting a close may let other tasks change the registry.
        sockets = [
            socket
            for socket in self.active_connections.get(key, set())
            if self.socket_users.get(socket) == target
        ]
        for socket in sockets:
            try:
                await socket.close(code=code, reason="No longer a member of this chat room")
            except Exception as e:
                # Already closed or broken transport: nothing more to tell the client.
                logger.debug("Socket close failed room_id=%s error=%s", key, type(e).__name__)
            finally:
                self.disconnect(socket, key)
        logger.info("Sockets closed for user room_id=%s closed=%d", key, len(sockets))
        return len(sockets)

    async def broadcast_to_users(self, message: str, user_ids: Set[str]) -> int:
        """Send a text frame to every socket, in any room, owned by one of ``user_ids``.

        Used for chat-list updates (``last_message_updated``): a user sees the update
        in whichever room they have open, but only if they are a member of the room
        the update is about. SECURITY: this replaced a send-to-every-socket broadcast
        that leaked message text across rooms (security review, 2026-11-26).

        Args:
            message: Already-serialized JSON string.
            user_ids: Allowed recipients (user ids as strings).

        Returns:
            Number of sockets the frame was sent to.
        """
        # Snapshot: sends await, and connects/disconnects may change the dicts meanwhile.
        targets: List[Tuple[WebSocket, str]] = []
        for room_key, sockets in list(self.active_connections.items()):
            for socket in list(sockets):
                if self.socket_users.get(socket) in user_ids:
                    targets.append((socket, room_key))
        # Concurrent sends with a per-socket timeout (see _send_with_timeout).
        results = await asyncio.gather(
            *(_send_with_timeout(socket, message) for socket, _ in targets)
        )
        delivered = 0
        for (socket, room_key), ok in zip(targets, results):
            if ok:
                delivered += 1
            else:
                self.disconnect(socket, room_key)
        logger.debug("Member broadcast done delivered=%d", delivered)
        return delivered


websocket_service = WebSocketService()