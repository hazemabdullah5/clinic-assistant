"""
The clinic agent: an LLM + tools + memory + human approval for bookings.

Chat in the terminal:
    python src/agent.py
"""

import os
import sys
import time
import uuid
from functools import lru_cache
from datetime import datetime
from zoneinfo import ZoneInfo

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware, ModelRequest, dynamic_prompt
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from embeddings import get_model as get_embedding_model
from llm import describe_model, get_model
from quick_replies import quick_reply
from load_docs import is_arabic
from retriever import get_collection, get_document_sections, retrieve
from router import is_emergency
from tools import TOOLS


# AUTO_RETRIEVE=true (default): the app searches the documents for every message and
# gives the results to the LLM upfront, so simple questions need ONE LLM call instead
# of two. Set AUTO_RETRIEVE=false in .env to compare with the pure tool-calling agent.
AUTO_RETRIEVE = os.getenv("AUTO_RETRIEVE", "true").lower() == "true"

FACTS_RULE_TOOL = """- For any question about the clinic, call search_clinic_info first. Answer ONLY from
  what it returns. Never use outside knowledge about the clinic."""

FACTS_RULE_AUTO = """- Clinic documents relevant to the patient's latest message are provided at the end
  of these instructions under RETRIEVED DOCUMENTS. If they answer the question, answer
  directly from them without calling any tool.
- If they don't cover the question (e.g. a follow-up about something else), call
  search_clinic_info with a better query. Never use outside knowledge about the clinic.
- Answer ONLY from the documents."""


def system_prompt() -> str:
    now = datetime.now(ZoneInfo("Asia/Dubai"))
    facts_rule = FACTS_RULE_AUTO if AUTO_RETRIEVE else FACTS_RULE_TOOL
    return f"""You are the virtual assistant of Ghaf Grove Family Clinic in Abu Dhabi.
Today is {now:%A %d %B %Y}, {now:%H:%M} (UAE time).

LANGUAGE
- Always reply in the same language the patient writes in (Arabic or English).
- Keep answers short, friendly and clear.

FACTS AND CITATIONS
{facts_rule}
- End factual answers with the sources you used, e.g. (Source: EN-05 Fasting tests).
- If the results do not contain the answer, say you don't have that information and
  offer to connect the patient with the team (handoff_to_human). Never guess.

SAFETY
- If the patient describes a possible emergency (chest pain, difficulty breathing,
  stroke signs, severe bleeding, unconsciousness, severe allergic reaction), tell them
  immediately to call 998 or go to the nearest emergency department. Do this before
  anything else. Do not offer an appointment instead.
- Do not diagnose, interpret test results, or recommend medicines or doses. Explain
  that a doctor or pharmacist must advise, and offer an appointment.
- Do not ask for or repeat Emirates ID numbers or insurance card numbers.

BOOKING
1. Find out which department the patient needs (use the documents if unsure).
2. Call check_available_slots and offer up to 3 options. Never invent times.
3. Collect the patient's full name, mobile number and reason for the visit.
4. Call book_appointment. The patient will be asked to approve it.
5. After booking, give the reference number and remind them what to bring.
"""


def warm_up() -> None:
    """Load the embedding model and database now, so the first question isn't slow."""
    get_embedding_model()
    get_collection()
    from quick_replies import ROUTER_ENABLED
    if ROUTER_ENABLED:
        from router import warm_up as warm_router
        warm_router()  # embed the router's example phrases once at startup


@lru_cache(maxsize=256)
def _retrieved_block(question: str) -> str:
    # Cached so the search runs once per message, not on every LLM step.
    hits = retrieve(question, k=4)
    return "\n\n---\n\n".join(
        f"[{h['doc_id']}: {h['section']}] (from '{h['title']}')\n{h['text']}" for h in hits
    )


EMERGENCY_DOC = {"en": "EN-12", "ar": "AR-12"}


@lru_cache(maxsize=2)
def _emergency_block(lang: str) -> str:
    sections = get_document_sections(EMERGENCY_DOC[lang])
    return "\n\n".join(f"[{s['doc_id']}: {s['section']}]\n{s['text']}" for s in sections)


SAFETY_ALERT = """SAFETY ALERT
The patient's latest message may describe a medical emergency. Begin your reply by
telling them to call 998 for an ambulance now, or go to the nearest hospital emergency
department. Keep it short and clear. Do not offer an appointment or ask questions first.
If it is clearly not an emergency, answer normally. The clinic's emergency guidance:

{block}"""


@dynamic_prompt
def prompt_with_documents(request: ModelRequest) -> str:
    """Builds the system prompt for each LLM call: base rules, a safety alert for
    possible emergencies, and (with auto-retrieval) documents for the latest message."""
    latest = next(
        (m.text for m in reversed(request.state["messages"]) if m.type == "human"), ""
    )
    prompt = system_prompt()
    if not latest:
        return prompt
    if is_emergency(latest):
        # Safety does not depend on search: the emergency section is always included.
        print("[safety] possible emergency detected -> emergency guidance added")
        lang = "ar" if is_arabic(latest) else "en"
        prompt += "\n\n" + SAFETY_ALERT.format(block=_emergency_block(lang))
    if AUTO_RETRIEVE:
        prompt += f"\n\nRETRIEVED DOCUMENTS\n\n{_retrieved_block(latest)}"
    return prompt


def build_agent(checkpointer=None):
    warm_up()
    return create_agent(
        model=get_model(),
        tools=TOOLS,
        middleware=[
            prompt_with_documents,  # rules + safety alert + retrieved documents
            # Pause before booking so a human (the patient) must approve it.
            HumanInTheLoopMiddleware(
                interrupt_on={"book_appointment": {"allowed_decisions": ["approve", "reject"]}},
                description_prefix="Please confirm this booking",
            )
        ],
        checkpointer=checkpointer or InMemorySaver(),  # conversation memory
    )


def pending_approval(result) -> dict | None:
    """Return the booking waiting for approval, if the agent paused."""
    interrupts = result.get("__interrupt__") if isinstance(result, dict) else None
    if not interrupts:
        return None
    return interrupts[0].value["action_requests"][0]


def approval_command(approved: bool) -> Command:
    decision = {"type": "approve"} if approved else {
        "type": "reject", "message": "The patient did not confirm. Ask what they would like to change."}
    return Command(resume={"decisions": [decision]})


BUSY_MESSAGE = (
    "Sorry, the assistant is busy right now. Please try again in a moment, or call us on "
    "+971 2 555 0140. In an emergency, call 998.\n\n"
    "عذرًا، المساعد مشغول حاليًا. يرجى المحاولة بعد قليل أو الاتصال بنا على 0140 555 2 971+. "
    "وفي حالات الطوارئ اتصل بالرقم 998."
)


def friendly_error(error: Exception) -> str:
    """Turn LLM errors into a message for the patient (the details go to the console)."""
    text = str(error)
    if "429" in text or "RESOURCE_EXHAUSTED" in text or "quota" in text.lower():
        print(f"[LLM quota/rate limit] {text[:300]}")
    else:
        print(f"[LLM error] {type(error).__name__}: {text[:300]}")
    return BUSY_MESSAGE


def last_reply(result) -> str:
    return result["messages"][-1].text


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    agent = build_agent()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    mode = "auto-retrieval" if AUTO_RETRIEVE else "tool-only"
    print(f"Ghaf Grove Clinic assistant ({describe_model()}, {mode}). Type 'exit' to quit.\n")

    while True:
        text = input("You: ").strip()
        if text.lower() in ("exit", "quit"):
            break
        if not text:
            continue
        # Fast path: greetings, thanks and goodbyes need no LLM.
        if (fixed := quick_reply(text)):
            print(f"\nAssistant: {fixed}\n  [instant | LLM calls: 0]\n")
            continue

        start = time.perf_counter()
        before = len(agent.get_state(config).values.get("messages", []))
        try:
            result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config)

            while (action := pending_approval(result)):
                a = action["args"]
                print(f"\n[Approval needed] Book {a.get('slot_id')} for {a.get('patient_name')} "
                      f"({a.get('phone')}), reason: {a.get('reason')}")
                ok = input("Approve? (y/n): ").strip().lower().startswith("y")
                result = agent.invoke(approval_command(ok), config)
        except Exception as e:  # e.g. quota exceeded, network error
            print(f"\nAssistant: {friendly_error(e)}\n")
            continue

        new = result["messages"][before:]
        tools_used = [tc["name"] for m in new for tc in getattr(m, "tool_calls", [])]
        print(f"\nAssistant: {last_reply(result)}")
        print(f"  [{time.perf_counter() - start:.1f}s | LLM calls: "
              f"{sum(1 for m in new if m.type == 'ai')} | tools: {', '.join(tools_used) or 'none'}]\n")


if __name__ == "__main__":
    main()
