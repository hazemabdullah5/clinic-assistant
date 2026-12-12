"""
The clinic agent: an LLM + tools + memory + human approval for bookings.

Chat in the terminal:
    python src/agent.py
"""

import sys
import time
import uuid
from datetime import datetime
from zoneinfo import ZoneInfo

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from embeddings import get_model as get_embedding_model
from llm import describe_model, get_model
from retriever import get_collection
from tools import TOOLS


def system_prompt() -> str:
    now = datetime.now(ZoneInfo("Asia/Dubai"))
    return f"""You are the virtual assistant of Ghaf Grove Family Clinic in Abu Dhabi.
Today is {now:%A %d %B %Y}, {now:%H:%M} (UAE time).

LANGUAGE
- Always reply in the same language the patient writes in (Arabic or English).
- Keep answers short, friendly and clear.

FACTS AND CITATIONS
- For any question about the clinic, call search_clinic_info first. Answer ONLY from
  what it returns. Never use outside knowledge about the clinic.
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


def build_agent(checkpointer=None):
    warm_up()
    return create_agent(
        model=get_model(),
        tools=TOOLS,
        system_prompt=system_prompt(),
        middleware=[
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


def last_reply(result) -> str:
    return result["messages"][-1].text


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    agent = build_agent()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    print(f"Ghaf Grove Clinic assistant ({describe_model()}). Type 'exit' to quit.\n")

    while True:
        text = input("You: ").strip()
        if text.lower() in ("exit", "quit"):
            break
        if not text:
            continue
        start = time.perf_counter()
        before = len(agent.get_state(config).values.get("messages", []))
        result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config)

        while (action := pending_approval(result)):
            a = action["args"]
            print(f"\n[Approval needed] Book {a.get('slot_id')} for {a.get('patient_name')} "
                  f"({a.get('phone')}), reason: {a.get('reason')}")
            ok = input("Approve? (y/n): ").strip().lower().startswith("y")
            result = agent.invoke(approval_command(ok), config)

        new = result["messages"][before:]
        tools_used = [tc["name"] for m in new for tc in getattr(m, "tool_calls", [])]
        print(f"\nAssistant: {last_reply(result)}")
        print(f"  [{time.perf_counter() - start:.1f}s | LLM calls: "
              f"{sum(1 for m in new if m.type == 'ai')} | tools: {', '.join(tools_used) or 'none'}]\n")


if __name__ == "__main__":
    main()
