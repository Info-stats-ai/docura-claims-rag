"""FastAPI claims workspace: session login, granted claim file, grounded chat."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

from app.acl import allowed_claim_ids, can_access
from app.claims import claims_for, get_claim
from app.notify import send_to_user
from app.users import User, authenticate, get_user, login_usernames
from rag.ask import ask, ask_stream
from rag.chat_history import load_history
from rag.config import SESSION_SECRET
from rag.memory import save_rating

ROOT = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(ROOT / "templates"))
# Python 3.14 + Jinja2 LRUCache cannot hash the template cache key.
templates.env.cache = None

app = FastAPI(title="Docura claims workspace")
app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET,
    same_site="lax",
    https_only=False,
)


def current_user(request: Request) -> User | None:
    user_id = request.session.get("user_id")
    if not user_id:
        return None
    return get_user(user_id)


def _workspace_context(request: Request, user: User, claim_id: str | None):
    granted = claims_for(user)
    selected = None
    if claim_id and can_access(user, claim_id):
        selected = get_claim(claim_id)
    if selected is None and granted:
        selected = granted[0]
    return {
        "request": request,
        "user": user,
        "claims": granted,
        "claim": selected,
        "claim_id": (selected or {}).get("claim_id"),
    }


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request, error: str | None = None):
    if current_user(request):
        return RedirectResponse("/", status_code=303)
    return templates.TemplateResponse(
        request,
        "login.html",
        {"error": error, "login_usernames": login_usernames()},
    )


@app.post("/login")
async def login(request: Request, username: str = Form(...), password: str = Form(...)):
    user = authenticate(username, password)
    if not user:
        return templates.TemplateResponse(
            request,
            "login.html",
            {
                "error": "Invalid username or password.",
                "login_usernames": login_usernames(),
            },
            status_code=401,
        )
    request.session["user_id"] = user.id
    return RedirectResponse("/", status_code=303)


@app.post("/logout")
async def logout(request: Request):
    request.session.clear()
    return RedirectResponse("/login", status_code=303)


@app.get("/", response_class=HTMLResponse)
async def workspace(request: Request, claim_id: str | None = None):
    user = current_user(request)
    if not user:
        return RedirectResponse("/login", status_code=303)
    if claim_id and not can_access(user, claim_id):
        return RedirectResponse("/", status_code=303)
    return templates.TemplateResponse(
        request,
        "workspace.html",
        _workspace_context(request, user, claim_id),
    )


@app.post("/api/chat")
async def chat(request: Request):
    user = current_user(request)
    if not user:
        return JSONResponse({"detail": "Not logged in"}, status_code=401)
    body = await request.json()
    question = str(body.get("question") or "").strip()
    claim_id = str(body.get("claim_id") or "").strip()
    if not question:
        return JSONResponse({"detail": "Question is required"}, status_code=400)
    if not can_access(user, claim_id):
        # Unauthorized claim IDs are rejected before Pinecone is queried.
        return JSONResponse({"detail": "claim_id not in grants"}, status_code=401)
    result = ask(question, allowed_claim_ids=[claim_id], user_id=user.id, claim_id=claim_id)
    return {
        "answer": result["answer"],
        "llm": result["llm"],
        "sources": [
            {
                "rank": hit["rank"],
                "title": hit["title"],
                "source": hit["source"],
            }
            for hit in result["hits"]
        ],
    }


@app.post("/api/chat/stream")
async def chat_stream(request: Request):
    user = current_user(request)
    if not user:
        return JSONResponse({"detail": "Not logged in"}, status_code=401)
    body = await request.json()
    question = str(body.get("question") or "").strip()
    claim_id = str(body.get("claim_id") or "").strip()
    if not question:
        return JSONResponse({"detail": "Question is required"}, status_code=400)
    if not can_access(user, claim_id):
        return JSONResponse({"detail": "claim_id not in grants"}, status_code=401)

    def events():
        for event in ask_stream(
            question,
            allowed_claim_ids=[claim_id],
            user_id=user.id,
            claim_id=claim_id,
        ):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/api/chat/history")
async def chat_history(request: Request, claim_id: str = ""):
    user = current_user(request)
    if not user:
        return JSONResponse({"detail": "Not logged in"}, status_code=401)
    claim_id = claim_id.strip()
    if not can_access(user, claim_id):
        return JSONResponse({"detail": "claim_id not in grants"}, status_code=401)
    return {"claim_id": claim_id, "messages": load_history(user.id, claim_id)}


@app.post("/api/feedback")
async def feedback(request: Request):
    user = current_user(request)
    if not user:
        return JSONResponse({"detail": "Not logged in"}, status_code=401)
    body = await request.json()
    message_id = str(body.get("message_id") or "").strip()
    rating = str(body.get("rating") or "").strip()
    if not save_rating(user.id, message_id, rating):
        return JSONResponse({"detail": "Could not save that rating"}, status_code=400)
    return {"ok": True}


@app.post("/api/email-claim")
async def email_claim(request: Request):
    user = current_user(request)
    if not user:
        return JSONResponse({"detail": "Not logged in"}, status_code=401)
    body = await request.json()
    claim_id = str(body.get("claim_id") or "").strip()
    if not can_access(user, claim_id):
        return JSONResponse({"detail": "claim_id not in grants"}, status_code=401)
    if not user.email:
        return JSONResponse({"detail": "No email address on this account"}, status_code=400)
    claim = get_claim(claim_id)
    if not claim:
        return JSONResponse({"detail": "Claim file not found"}, status_code=404)
    ok = send_to_user(user, claim_id, scraped=claim)
    if not ok:
        return JSONResponse({"detail": "Email was not sent"}, status_code=502)
    return {"ok": True, "claim_id": claim_id}


@app.get("/api/me")
async def me(request: Request):
    user = current_user(request)
    if not user:
        return JSONResponse({"detail": "Not logged in"}, status_code=401)
    return {
        "id": user.id,
        "role": user.role,
        "display_name": user.display_name,
        "allowed_claim_ids": allowed_claim_ids(user),
    }
