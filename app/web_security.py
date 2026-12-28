"""Authentication and browser request checks for the web interface."""
import hmac
import secrets
from urllib.parse import urlsplit

from fastapi import Request
from fastapi.responses import JSONResponse, RedirectResponse

from app.config import settings

TOKEN = settings.web_token or secrets.token_urlsafe(32)
COOKIE = "knights_session"
if len(TOKEN) < 24:
    raise RuntimeError("KNIGHTS_WEB_TOKEN must contain at least 24 characters")


def valid_token(value: str) -> bool:
    return hmac.compare_digest(value.encode("utf-8"), TOKEN.encode("utf-8"))


def authenticated(request: Request) -> bool:
    auth = request.headers.get("authorization", "")
    if auth.startswith("Bearer ") and valid_token(auth[7:]):
        return True
    return valid_token(request.cookies.get(COOKIE, ""))


async def protect_request(request: Request, call_next):
    allowed = {host.strip().lower() for host in settings.web_allowed_hosts.split(",") if host.strip()}
    try:
        host = request.url.hostname
    except ValueError:
        host = None
    if not host or host.lower() not in allowed:
        return JSONResponse({"detail": "Host not allowed"}, status_code=400)

    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        origin = request.headers.get("origin")
        if request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"detail": "Cross-site request blocked"}, status_code=403)
        if origin:
            try:
                parsed = urlsplit(origin)
                same_origin = (parsed.scheme == request.url.scheme and
                               parsed.netloc.lower() == request.url.netloc.lower() and
                               not parsed.path and not parsed.query and not parsed.fragment)
            except ValueError:
                same_origin = False
            if not same_origin:
                return JSONResponse({"detail": "Cross-origin request blocked"}, status_code=403)

    public = request.url.path in {"/health", "/login"} or request.url.path.startswith("/static/")
    if not public and not authenticated(request):
        if request.method == "GET" and (request.url.path == "/" or
                request.url.path.startswith("/task/") or request.url.path == "/sessions-page"):
            return RedirectResponse("/login", status_code=303)
        return JSONResponse({"detail": "Authentication required"}, status_code=401,
                            headers={"WWW-Authenticate": "Bearer"})
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Cache-Control"] = "no-store"
    return response
