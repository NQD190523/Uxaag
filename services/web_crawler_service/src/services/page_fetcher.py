"""Page fetcher (services layer): download one web page safely.

Redirects are followed by hand rather than by httpx, so that the SSRF guard
(``core/url_guard.py``) runs on every hop. The body is streamed and reading stops at
``CRAWL_MAX_BYTES``, so a huge or endless response cannot exhaust memory.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from urllib.parse import urljoin

import httpx

from core import config
from core.url_guard import assert_url_allowed

# Content types the converter understands. Anything else (PDF, images, JSON) is refused.
HTML_TYPES = frozenset({"text/html", "application/xhtml+xml"})
TEXT_TYPES = frozenset({"text/plain", "text/markdown"})


class FetchError(Exception):
    """The page could not be fetched. The message is safe to show to the user."""


@dataclass(frozen=True)
class FetchedPage:
    """A downloaded page.

    Attributes:
        url: Final URL after redirects.
        content_type: Lower-cased media type without parameters, e.g. ``text/html``.
        body: Raw bytes. HTML stays bytes so BeautifulSoup can read the page's own
            ``<meta charset>``.
        encoding: Charset from the ``Content-Type`` header, if any.
    """

    url: str
    content_type: str
    body: bytes
    encoding: str | None


def _media_type(header: str | None) -> str:
    """Return ``"text/html"`` from ``"text/html; charset=utf-8"`` (lower-cased)."""
    return (header or "").split(";", 1)[0].strip().lower()


async def fetch_page(url: str, *, transport: httpx.AsyncBaseTransport | None = None) -> FetchedPage:
    """Fetch ``url``, following at most ``CRAWL_MAX_REDIRECTS`` redirects.

    Args:
        url: Absolute http(s) URL given by the user.
        transport: Test hook; production uses httpx's default network transport.

    Returns:
        The final page.

    Raises:
        UrlNotAllowedError: The URL or a redirect target fails the SSRF guard.
        FetchError: Network error, the total ``CRAWL_TIMEOUT_SECONDS`` deadline passed,
            non-200 status, unsupported content type, body over the size limit or too
            many redirects.
    """
    # One deadline for the whole fetch (all hops, DNS and body). httpx's own timeout
    # applies to each connect/read separately, so a server sending one byte every few
    # seconds could otherwise hold a fetch open for hours.
    try:
        async with asyncio.timeout(config.CRAWL_TIMEOUT_SECONDS):
            return await _fetch_with_redirects(url.strip(), transport)
    except TimeoutError as e:
        raise FetchError("The site took too long to answer") from e


def _pinned_request_parts(url: str, ip: str) -> tuple[httpx.URL, str, str]:
    """Split a URL into the pinned request target, the ``Host`` header and the SNI name.

    The connection goes to ``ip`` (already validated by the SSRF guard), while the
    certificate and the virtual host still belong to the original name. Scheme, path,
    query and an explicit port are kept as written.

    Args:
        url: Absolute http(s) URL with the original host name.
        ip: The validated public IP address to connect to.

    Returns:
        ``(target_url, host_header, hostname)``. ``target_url`` uses ``ip`` as its host,
        ``host_header`` is the original host (plus ``:port`` for a non-default port) and
        ``hostname`` is the original host name, used for TLS SNI and certificate checks.
    """
    parsed = httpx.URL(url)
    # raw_host is the punycode form httpx connects to; IPv6 literals need brackets in
    # a URL and in a Host header.
    hostname = parsed.raw_host.decode("ascii")
    ip_host = f"[{ip}]" if ":" in ip else ip
    host_header = f"[{hostname}]" if ":" in hostname else hostname
    if parsed.port is not None:
        # Only an explicit port is kept, so the default port is never written out.
        ip_host = f"{ip_host}:{parsed.port}"
        host_header = f"{host_header}:{parsed.port}"
    target = httpx.URL(f"{parsed.scheme}://{ip_host}{parsed.raw_path.decode('ascii')}")
    return target, host_header, hostname


async def _fetch_with_redirects(
    current: str, transport: httpx.AsyncBaseTransport | None
) -> FetchedPage:
    """Follow redirects by hand, running the SSRF guard and the IP pin on every hop.

    Each hop resolves and validates its host once, then connects only to those
    validated addresses, IPv4 first (see ``_send_pinned``). This closes the DNS rebinding gap: httpx
    never looks the name up again, so a second answer cannot send the request to an
    internal address.

    Raises:
        UrlNotAllowedError, FetchError: As described in ``fetch_page``.
    """
    # trust_env=False: an HTTP(S)_PROXY from the environment would make the proxy, not
    # us, connect to the target, so the address check would no longer protect anything.
    async with httpx.AsyncClient(
        timeout=config.CRAWL_TIMEOUT_SECONDS,
        follow_redirects=False,
        trust_env=False,
        transport=transport,
        # No keep-alive: the pool is keyed by (scheme, IP, port), so a redirect to
        # another host on the same IP would reuse a TLS connection whose certificate
        # was only checked for the first host.
        limits=httpx.Limits(max_keepalive_connections=0),
        headers={
            "User-Agent": config.CRAWLER_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1",
        },
    ) as client:
        for _hop in range(config.CRAWL_MAX_REDIRECTS + 1):
            addresses = _connect_order(await assert_url_allowed(current))
            try:
                response = await _send_pinned(client, current, addresses)
                try:
                    if response.is_redirect:
                        location = response.headers.get("location")
                        if not location:
                            raise FetchError("Redirect without a target")
                        # Location may be relative to the URL that sent it. Join against
                        # the original URL, never the pinned IP URL.
                        current = urljoin(current, location)
                        continue
                    return await _read_page(current, response)
                finally:
                    await response.aclose()
            except httpx.TimeoutException as e:
                raise FetchError("The site took too long to answer") from e
            except httpx.HTTPError as e:
                raise FetchError("The site could not be reached") from e
    raise FetchError("Too many redirects")


def _connect_order(addresses: list[str]) -> list[str]:
    """Return the validated addresses with IPv4 first.

    ``resolve_host`` sorts as strings, which can put IPv6 first; many hosts (Docker's
    default network included) have no IPv6 route, so IPv4 is the safer first try.
    """
    return sorted(addresses, key=lambda a: ":" in a)


async def _send_pinned(
    client: httpx.AsyncClient, url: str, addresses: list[str]
) -> httpx.Response:
    """Send GET ``url`` to each validated address in turn until one connects.

    Only addresses the SSRF guard approved are tried, so falling back never reaches
    an unchecked IP, and each attempt still verifies the certificate for the real
    host. Only connection failures (httpcore also reports TLS failures as
    ``ConnectError``) move on to the next address; other errors are raised at once.

    Raises:
        httpx.HTTPError: The last connection error, or any non-connect error.
    """
    last_error: httpx.ConnectError | None = None
    for address in addresses:
        target, host_header, hostname = _pinned_request_parts(url, address)
        # sni_hostname makes httpcore use the original name for TLS SNI and for
        # certificate verification, so the pinned IP still needs a valid cert for the
        # real host. It is only meaningful for https.
        extensions = {"sni_hostname": hostname} if target.scheme == "https" else {}
        request = client.build_request(
            "GET", target, headers={"Host": host_header}, extensions=extensions
        )
        try:
            return await client.send(request, stream=True)
        except httpx.ConnectError as e:
            last_error = e
    assert last_error is not None  # assert_url_allowed never returns an empty list
    raise last_error


async def _read_page(url: str, response: httpx.Response) -> FetchedPage:
    """Check status and type, then read the body up to the size limit.

    Raises:
        FetchError: Non-200 status, unsupported type or body too large.
    """
    if response.status_code != 200:
        raise FetchError(f"The site answered with HTTP {response.status_code}")
    media_type = _media_type(response.headers.get("content-type"))
    if media_type not in HTML_TYPES | TEXT_TYPES:
        raise FetchError(f"Unsupported content type: {media_type or 'unknown'}")

    limit = config.CRAWL_MAX_BYTES
    declared = response.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        raise FetchError("The page is too large to import")
    chunks: list[bytes] = []
    size = 0
    # Count bytes as they arrive: Content-Length can be missing or wrong.
    async for chunk in response.aiter_bytes():
        size += len(chunk)
        if size > limit:
            raise FetchError("The page is too large to import")
        chunks.append(chunk)
    return FetchedPage(
        url=url,
        content_type=media_type,
        body=b"".join(chunks),
        encoding=response.charset_encoding,
    )
