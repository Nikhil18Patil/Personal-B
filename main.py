"""Backend API only. The frontend is hosted separately and talks to this over HTTPS + CORS.

Auth model (cross-origin friendly):
  * Login is a top-level browser redirect to /auth/google/login (a short-lived state cookie guards it).
  * After Google, the callback redirects to FRONTEND_URL#token=<our JWT>.
  * The frontend keeps the token and sends `Authorization: Bearer <token>` on every API call.
  * Plugin connect is an authenticated POST that returns Google's consent URL; the frontend navigates to it.
"""
import hashlib
import logging
import secrets
from contextlib import asynccontextmanager
from urllib.parse import urlencode, urlparse

import jwt
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src import google, plugins
from src.config import get_settings
from src.db import User, get_db, init_db
from src.security import create_access_token, create_jwt, decode_jwt, get_current_user

load_dotenv()
settings = get_settings()
log = logging.getLogger("app")
STATE_COOKIE = "oauth_state"


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="Chat API", lifespan=lifespan)

# Auth uses a Bearer header, not cookies, so credentials are not needed on CORS.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip().rstrip("/") for o in settings.cors_origins.split(",") if o.strip()],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------ helpers
def _bind(binder: str) -> str:
    return hashlib.sha256(binder.encode()).hexdigest()


def _front(**params) -> str:
    """Frontend URL with query params (used for non-secret results like plugin_connected)."""
    return f"{settings.frontend_url}?{urlencode(params)}"


def _front_login(token: str) -> str:
    """Token goes in the URL fragment: fragments are never sent to servers or logged."""
    return f"{settings.frontend_url}#{urlencode({'token': token})}"


def _google_url(state_claims: dict, *, scopes: str | None = None, login_hint: str | None = None) -> str:
    state = create_jwt({"type": "state", **state_claims}, expires_minutes=10)
    return google.build_auth_url(state, scopes, login_hint)


def _canonical_host_redirect(request: Request, r: int):
    """The state cookie is per host: start on the same host Google will return to."""
    expected = urlparse(settings.google_redirect_uri)
    if not r and request.headers.get("host", "") != expected.netloc:
        return RedirectResponse(f"{expected.scheme}://{expected.netloc}{request.url.path}?r=1")
    return None


# ------------------------------------------------------------------ health
@app.get("/")
def health():
    return {"status": "ok"}


# ------------------------------------------------------------------ auth
@app.get("/auth/google/login")
def google_login(request: Request, r: int = 0):
    """Top-level navigation from the frontend. Login and signup are the same: callback creates the user."""
    if redirect := _canonical_host_redirect(request, r):
        return redirect

    # One random value per browser; its hash is signed into `state` (login CSRF protection)
    binder = request.cookies.get(STATE_COOKIE) or secrets.token_urlsafe(32)
    resp = RedirectResponse(_google_url({"purpose": "login", "bind": _bind(binder)}))
    resp.set_cookie(STATE_COOKIE, binder, max_age=600, httponly=True, secure=settings.cookie_secure, samesite="lax")
    return resp


@app.get("/auth/google/callback")
async def google_callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
    db: Session = Depends(get_db),
):
    if error:  # user clicked "Cancel" on Google's screen
        purpose = "login"
        try:
            purpose = decode_jwt(state or "").get("purpose", "login")
        except jwt.PyJWTError:
            pass
        if purpose == "plugin":
            return RedirectResponse(_front(plugin_error="cancelled" if error == "access_denied" else error))
        return RedirectResponse(_front(auth_error=error))
    if not code or not state:
        raise HTTPException(400, "Missing code or state")

    # 1. verify our signed state token
    try:
        data = decode_jwt(state)
    except jwt.ExpiredSignatureError:
        raise HTTPException(400, "Sign-in took too long (over 10 minutes). Please try again.")
    except jwt.PyJWTError:
        raise HTTPException(400, "Invalid sign-in state. Please start again.")
    if data.get("type") != "state":
        raise HTTPException(400, "Invalid sign-in state. Please start again.")

    purpose = data.get("purpose", "login")

    # Login must come back to the same browser that started it. (Plugin connect is started by an
    # authenticated API call from the frontend, so its state is bound to the user id instead,
    # and the callback below checks that the Google account matches that user.)
    if purpose == "login":
        binder = request.cookies.get(STATE_COOKIE)
        if not binder:
            raise HTTPException(
                400,
                f"Sign-in cookie missing. The callback arrived at '{request.headers.get('host')}' but the "
                "cookie was set for a different host, or was blocked. Start sign-in again from the app, "
                f"and make sure GOOGLE_REDIRECT_URI ('{urlparse(settings.google_redirect_uri).netloc}') points at this backend.",
            )
        if not secrets.compare_digest(str(data.get("bind")), _bind(binder)):
            raise HTTPException(400, "Sign-in was started in a different browser or host. Please try again.")

    # 2. code -> Google tokens (`scope` in the response lists everything granted so far)
    try:
        tokens = await google.exchange_code(code)
        info = await google.fetch_userinfo(tokens["access_token"])
    except Exception:
        log.exception("Google token exchange failed")
        raise HTTPException(502, "Could not complete Google sign-in")

    if not info.get("email") or not info.get("email_verified", False):
        raise HTTPException(400, "Your Google email is not verified")

    # ---- plugin connect / reconnect: adds permissions, does NOT change who is logged in
    if purpose == "plugin":
        user = db.get(User, int(data.get("uid", 0)))
        plugin = plugins.PLUGINS.get(data.get("plugin", ""))
        if not user or not plugin:
            raise HTTPException(400, "Unknown user or plugin")
        if user.google_sub != info["sub"]:
            return RedirectResponse(_front(plugin_error="wrong_account", plugin=plugin.id))

        google.save_google_tokens(db, user, tokens)  # replaces tokens with the merged-scope ones
        if not plugins.scopes_satisfied(tokens.get("scope"), plugin.scopes):
            return RedirectResponse(_front(plugin_error="missing_scopes", plugin=plugin.id))
        plugins.mark_connected(db, user, plugin.id)
        return RedirectResponse(_front(plugin_connected=plugin.id))

    # ---- normal login / signup
    user = google.upsert_user(db, info)
    google.save_google_tokens(db, user, tokens)

    resp = RedirectResponse(_front_login(create_access_token(user)))
    resp.delete_cookie(STATE_COOKIE)
    return resp


@app.get("/auth/me")
def me(user: User = Depends(get_current_user)):
    return {"id": user.id, "email": user.email, "name": user.name, "picture": user.picture}


@app.post("/auth/logout")
def logout():
    """Tokens are stateless: the frontend logs out by deleting its copy."""
    return {"ok": True}


# --------------------------------------------------------------- plugins
@app.get("/plugins")
def list_plugins(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return plugins.status_for_user(db, user)


@app.post("/plugins/{plugin_id}/connect")
def connect_plugin(plugin_id: str, user: User = Depends(get_current_user)):
    """Incremental consent. Returns Google's consent URL; the frontend then navigates to it.
    (A POST with a Bearer header, because a plain link can't carry the Authorization header.)"""
    plugin = plugins.PLUGINS.get(plugin_id)
    if not plugin:
        raise HTTPException(404, "Unknown plugin")
    url = _google_url(
        {"purpose": "plugin", "plugin": plugin.id, "uid": user.id},
        scopes="openid email profile " + " ".join(plugin.scopes),
        login_hint=user.email,
    )
    return {"url": url}


@app.post("/plugins/{plugin_id}/disconnect")
def disconnect_plugin(plugin_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Switches the plugin off for this app. Google keeps the grant until the user removes it at
    https://myaccount.google.com/permissions"""
    if plugin_id not in plugins.PLUGINS:
        raise HTTPException(404, "Unknown plugin")
    plugins.disconnect(db, user, plugin_id)
    return {"ok": True}


# ------------------------------------------------------------------ chat
class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    thread_id: str = Field(default="default", max_length=64)


@app.post("/chat")
async def chat(body: ChatIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    from src.agent import run_chat  # imported here so login works even before agent deps are installed

    try:
        reply = await run_chat(db, user, body.thread_id, body.message)
    except google.ReauthRequired:
        raise HTTPException(409, "Google access expired. Reconnect your Google plugins in the sidebar.")
    except Exception:
        log.exception("chat failed")
        raise HTTPException(500, "The assistant hit an error. Start a new chat and try again.")
    return {"reply": reply}
