"""
REST API for the clinic agent, plus the embeddable website chat widget.

Run locally (from the project folder, with the virtual environment active):
    uvicorn api:app --port 8000

Then open:
    http://localhost:8000          demo clinic website with the chat bubble
    http://localhost:8000/docs     interactive API documentation

Any website can add the assistant with one line:
    <script src="https://YOUR-API-ADDRESS/widget.js" defer></script>

Endpoints
    POST /chat           send a message, get the reply (and any booking to confirm)
    POST /chat/confirm   approve or cancel a booking the agent prepared
    GET  /health         "starting" while models load, then "ready"
"""

import os
import re
import sys
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from agent import (  # noqa: E402
    approval_command, build_agent, friendly_error, last_reply, pending_approval,
)
from clinic_calendar import get_slot  # noqa: E402
from llm import describe_model  # noqa: E402
from quick_replies import quick_reply  # noqa: E402
from router import is_emergency  # noqa: E402

WEB_DIR = ROOT / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the agent in the background so /health answers immediately.
    threading.Thread(target=_load_agent, daemon=True).start()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Ghaf Grove Clinic Assistant API",
    version="1.0",
    description="Bilingual (Arabic/English) clinic assistant: answers from clinic documents, "
                "handles emergencies safely, and books appointments with patient confirmation. "
                "Fictional clinic, portfolio demo.",
)

# Which websites may call the API from the browser. "*" is fine for a demo;
# for a real clinic set ALLOWED_ORIGINS=https://www.their-clinic.ae
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# ---------------------------------------------------------------------------
# The agent: built once, in the background, so the server answers /health
# immediately while the embedding model loads (about 30-60 s on a small server).
# ---------------------------------------------------------------------------
_agent = None
_agent_ready = threading.Event()
_agent_lock = threading.Lock()


def _load_agent() -> None:
    global _agent
    with _agent_lock:
        if _agent is None:
            _agent = build_agent()
            _agent_ready.set()


def get_agent():
    if not _agent_ready.wait(timeout=180):
        raise HTTPException(503, "The assistant is still starting. Please try again in a minute.")
    return _agent


# ---------------------------------------------------------------------------
# Rate limit: protects your LLM quota when the widget is on a public website.
# Simple in-memory version (per server); production would use Redis or a gateway.
# ---------------------------------------------------------------------------
RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_10_MIN", "30"))
_requests: dict[str, deque] = defaultdict(deque)
_rate_lock = threading.Lock()


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")  # set by Azure's front door
    return forwarded.split(",")[0].strip() if forwarded else (request.client.host if request.client else "unknown")


def _check_rate_limit(request: Request) -> None:
    now, ip = time.time(), _client_ip(request)
    with _rate_lock:
        q = _requests[ip]
        while q and now - q[0] > 600:
            q.popleft()
        if len(q) >= RATE_LIMIT:
            raise HTTPException(429, "Too many messages. Please wait a few minutes, or call +971 2 555 0140.")
        q.append(now)


# ---------------------------------------------------------------------------
# Request / response shapes (also shown in /docs)
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000, examples=["What are your Friday hours?"])
    conversation_id: str | None = Field(
        default=None, description="Omit on the first message; send back the returned value after that.")


class ConfirmRequest(BaseModel):
    conversation_id: str
    approve: bool


class Booking(BaseModel):
    slot_id: str
    when: str | None
    doctor: str | None
    department: str | None
    patient_name: str | None
    phone: str | None
    reason: str | None


class ChatResponse(BaseModel):
    conversation_id: str
    reply: str
    source: str = Field(description="instant (no LLM), agent, or error")
    emergency: bool
    pending_booking: Booking | None = None
    seconds: float


_ID = re.compile(r"^[a-f0-9]{32}$")
_pending: dict[str, dict] = {}  # conversation_id -> booking waiting for approval
_pending_lock = threading.Lock()

CONFIRM_PROMPT = ("Please check the booking details below and confirm.\n"
                  "يرجى مراجعة تفاصيل الحجز أدناه وتأكيدها.")


def _config(conversation_id: str) -> dict:
    return {"configurable": {"thread_id": f"web-{conversation_id}"}}


def _booking_details(action: dict) -> Booking:
    args = action.get("args", {})
    slot = get_slot(args.get("slot_id", ""))
    return Booking(
        slot_id=args.get("slot_id", ""),
        when=f"{slot['start']:%A %d %B %Y, %H:%M}" if slot else None,
        doctor=slot["doctor"] if slot else None,
        department=slot["department"] if slot else None,
        patient_name=args.get("patient_name"),
        phone=args.get("phone"),
        reason=args.get("reason"),
    )


def _respond(conversation_id: str, result, emergency: bool, start: float) -> ChatResponse:
    action = pending_approval(result)
    if action:
        with _pending_lock:
            _pending[conversation_id] = action
        reply = last_reply(result).strip() or CONFIRM_PROMPT
        booking = _booking_details(action)
    else:
        reply, booking = last_reply(result), None
    return ChatResponse(conversation_id=conversation_id, reply=reply, source="agent",
                        emergency=emergency, pending_booking=booking,
                        seconds=round(time.perf_counter() - start, 2))


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request) -> ChatResponse:
    _check_rate_limit(request)
    start = time.perf_counter()
    conversation_id = req.conversation_id if req.conversation_id and _ID.match(req.conversation_id) \
        else uuid.uuid4().hex
    message = req.message.strip()

    with _pending_lock:
        if conversation_id in _pending:
            raise HTTPException(409, "A booking is waiting for confirmation. Use /chat/confirm first.")

    # Fast path: greetings, thanks and off-topic need no LLM.
    if (fixed := quick_reply(message)):
        return ChatResponse(conversation_id=conversation_id, reply=fixed, source="instant",
                            emergency=False, seconds=round(time.perf_counter() - start, 2))

    emergency = is_emergency(message)
    try:
        result = get_agent().invoke({"messages": [{"role": "user", "content": message}]},
                                    _config(conversation_id))
    except HTTPException:
        raise
    except Exception as e:  # quota, network...: friendly message, never a raw error
        return ChatResponse(conversation_id=conversation_id, reply=friendly_error(e), source="error",
                            emergency=emergency, seconds=round(time.perf_counter() - start, 2))
    return _respond(conversation_id, result, emergency, start)


@app.post("/chat/confirm", response_model=ChatResponse)
def confirm(req: ConfirmRequest, request: Request) -> ChatResponse:
    _check_rate_limit(request)
    start = time.perf_counter()
    with _pending_lock:
        action = _pending.pop(req.conversation_id, None)
    if action is None:
        raise HTTPException(409, "There is no booking waiting for confirmation in this conversation.")
    try:
        result = get_agent().invoke(approval_command(req.approve), _config(req.conversation_id))
    except Exception as e:
        return ChatResponse(conversation_id=req.conversation_id, reply=friendly_error(e),
                            source="error", emergency=False,
                            seconds=round(time.perf_counter() - start, 2))
    return _respond(req.conversation_id, result, False, start)


@app.get("/health")
def health() -> dict:
    return {"status": "ready" if _agent_ready.is_set() else "starting", "llm": describe_model()}


@app.get("/", include_in_schema=False)
def demo_site() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/widget.js", include_in_schema=False)
def widget() -> FileResponse:
    return FileResponse(WEB_DIR / "widget.js", media_type="application/javascript")
