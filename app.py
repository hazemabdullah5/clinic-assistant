"""
Chat interface for the clinic agent.

Run from the project folder:
    streamlit run app.py
"""

import hmac
import os
import sys
import uuid
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from agent import (  # noqa: E402
    approval_command, build_agent, friendly_error, last_reply, pending_approval,
)
from llm import describe_model  # noqa: E402
from quick_replies import quick_reply  # noqa: E402

st.set_page_config(page_title="Ghaf Grove Clinic Assistant", page_icon="🌿")

# ---- Optional demo password ------------------------------------------------
# When deployed publicly, set DEMO_PASSWORD so strangers can't use your LLM quota.
# Locally (no DEMO_PASSWORD set) the app opens directly.
DEMO_PASSWORD = os.getenv("DEMO_PASSWORD", "")
if DEMO_PASSWORD and not st.session_state.get("authenticated"):
    st.title("🌿 Clinic Assistant · demo")
    st.caption("Portfolio demo with a fictional clinic. Enter the demo password to continue.")
    entered = st.text_input("Password", type="password")
    if entered:
        if hmac.compare_digest(entered, DEMO_PASSWORD):
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Wrong password.")
    st.stop()


@st.cache_resource(show_spinner="Loading the assistant...")
def get_agent():
    # One agent for the whole app; each browser session has its own thread_id.
    return build_agent()


def new_conversation():
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.history = []
    st.session_state.pending = None


if "thread_id" not in st.session_state:
    new_conversation()

agent = get_agent()
config = {"configurable": {"thread_id": st.session_state.thread_id}}


def run(payload):
    """Call the agent; on errors (e.g. quota exceeded) show a friendly message instead of crashing."""
    try:
        handle(agent.invoke(payload, config))
    except Exception as e:
        st.session_state.pending = None
        st.session_state.history.append(("assistant", friendly_error(e)))


def handle(result):
    """Store the agent's reply, or the booking waiting for approval."""
    action = pending_approval(result)
    if action:
        st.session_state.pending = action
    else:
        st.session_state.pending = None
        st.session_state.history.append(("assistant", last_reply(result)))


# ---- Sidebar -------------------------------------------------------------
with st.sidebar:
    st.header("Ghaf Grove Clinic")
    st.caption("Portfolio demo · fictional clinic")
    st.caption(f"Model: {describe_model()}")
    if st.button("New conversation"):
        new_conversation()
        st.rerun()
    st.markdown("**Try asking:**")
    examples = [
        "What are your opening hours on Friday?",
        "How long should I fast before a cholesterol test?",
        "I'd like a dermatology appointment next week",
        "هل تقبلون تأمين فالكون؟",
        "أريد موعدًا لطفلي في طب الأطفال",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state.queued = ex
            st.rerun()

# ---- Chat ------------------------------------------------------------------
st.title("🌿 Clinic Assistant · المساعد الافتراضي")

for role, text in st.session_state.history:
    with st.chat_message(role):
        st.markdown(text)

# Booking approval box
if st.session_state.pending:
    a = st.session_state.pending["args"]
    with st.chat_message("assistant"):
        st.info(
            f"**Please confirm this booking / يرجى تأكيد الحجز**\n\n"
            f"- Slot: `{a.get('slot_id')}`\n- Name: {a.get('patient_name')}\n"
            f"- Phone: {a.get('phone')}\n- Reason: {a.get('reason')}"
        )
        c1, c2 = st.columns(2)
        if c1.button("✅ Confirm / تأكيد", use_container_width=True):
            with st.spinner("Booking..."):
                run(approval_command(True))
            st.rerun()
        if c2.button("❌ Cancel / إلغاء", use_container_width=True):
            with st.spinner("..."):
                run(approval_command(False))
            st.rerun()

prompt = st.chat_input(
    "Ask a question… / اكتب سؤالك…", disabled=bool(st.session_state.pending)
) or st.session_state.pop("queued", None)

if prompt:
    st.session_state.history.append(("user", prompt))
    with st.chat_message("user"):
        st.markdown(prompt)
    if (fixed := quick_reply(prompt)):  # greetings/thanks/bye: instant, no LLM
        st.session_state.history.append(("assistant", fixed))
    else:
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                run({"messages": [{"role": "user", "content": prompt}]})
    st.rerun()
