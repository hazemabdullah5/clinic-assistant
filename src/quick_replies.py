"""
Instant replies for pure small talk (greetings, thanks, goodbyes) in English and Arabic.

Only matches when the WHOLE message is small talk, so "Hi" gets an instant reply but
"Hi, I need an appointment" still goes to the agent. Real questions (hours, prices...)
are never answered here: they must always come from the documents.
"""

import os
import re

from load_docs import normalize_arabic

# Second layer: meaning-based router (handles typos, new phrasings, off-topic).
# Set ROUTER_ENABLED=false in .env to use only the exact patterns below.
ROUTER_ENABLED = os.getenv("ROUTER_ENABLED", "true").lower() == "true"

# Normalized forms (Arabic is normalized before matching, so أهلا / اهلاً both match).
_GREETINGS_EN = r"(hi+|hel+o+|helo|hey+|marhaba|ahlan|good (morning|afternoon|evening)|salam|assalamu? ?alaikum)"
_GREETINGS_AR = r"(مرحبا|اهلا|اهلا وسهلا|السلام عليكم|سلام|صباح الخير|مساء الخير|هلا)"
_HOW_EN = r"(how are (you|u|yo)( doing| today)?|how r u|kifak|kifik|kefak|keefak|shlonak|shlonik|shlounak|how'?s it going|how do you do|what'?s up|wassup)"
_HOW_AR = r"(كيف حالك|كيف الحال|كيفك|كيف انت|شلونك|شخبارك|علومك|اخبارك|ايش اخبارك|كيف حالكم)"
_THANKS_EN = r"(thanks?( you)?( (so|very) much)?|thx|thnx|thanx|thanq|ty|tysm|great,? thanks?|ok(ay)?,? thanks?)"
_THANKS_AR = r"(شكرا|شكرا جزيلا|شكرا لك|مشكور|يعطيك العافيه|جزاك الله خيرا)"
_BYE_EN = r"(bye+|goodbye|see you|that'?s all|no,? that'?s (all|it))"
_BYE_AR = r"(مع السلامه|الى اللقاء|وداعا|في امان الله)"

REPLIES = {
    "greeting": {
        "en": "Hello! 👋 I'm the Ghaf Grove Family Clinic assistant. I can answer questions "
              "about our services, hours, insurance and test preparation, or help you book "
              "an appointment. How can I help?",
        "ar": "مرحبًا! 👋 أنا المساعد الافتراضي لعيادة غاف غروف العائلية. يمكنني الإجابة عن "
              "أسئلتك حول خدماتنا وساعات العمل والتأمين والاستعداد للفحوصات، أو مساعدتك في "
              "حجز موعد. كيف يمكنني مساعدتك؟",
    },
    "how_are_you": {
        "en": "I'm doing well, thank you for asking! 😊 How can I help you today? I can "
              "answer questions about the clinic or help you book an appointment.",
        "ar": "أنا بخير، شكرًا لسؤالك! 😊 كيف يمكنني مساعدتك اليوم؟ يمكنني الإجابة عن "
              "أسئلتك حول العيادة أو مساعدتك في حجز موعد.",
    },
    "thanks": {
        "en": "You're welcome! Is there anything else I can help you with?",
        "ar": "على الرحب والسعة! هل هناك شيء آخر يمكنني مساعدتك فيه؟",
    },
    "bye": {
        "en": "Take care! If you need us, call +971 2 555 0140. In an emergency, call 998.",
        "ar": "نتمنى لك دوام الصحة! إذا احتجت إلينا اتصل على 0140 555 2 971+. وفي حالات الطوارئ اتصل بالرقم 998.",
    },
}

_PATTERNS = [
    # Greeting + "how are you" together (e.g. "hi, how are you") -> how_are_you reply
    ("how_are_you", "en", rf"{_GREETINGS_EN} {_HOW_EN}"),
    ("how_are_you", "ar", rf"{_GREETINGS_AR} {_HOW_AR}"),
    ("how_are_you", "en", _HOW_EN), ("how_are_you", "ar", _HOW_AR),
    ("greeting", "en", _GREETINGS_EN), ("greeting", "ar", _GREETINGS_AR),
    ("thanks", "en", _THANKS_EN), ("thanks", "ar", _THANKS_AR),
    ("bye", "en", _BYE_EN), ("bye", "ar", _BYE_AR),
]


def _clean(text: str) -> str:
    text = normalize_arabic(text.lower().strip())
    text = re.sub(r"[!.,؟?،؛;:🙂😊👋🙏\s]+", " ", text)  # drop punctuation and emojis
    return text.strip()


def quick_reply(message: str) -> str | None:
    """Return a fixed reply for small talk / off-topic messages, otherwise None.
    Layer 1: exact patterns (instant). Layer 2: meaning-based router (router.py)."""
    text = _clean(message)
    if len(text) > 40:  # layer 1 (exact patterns) only for short messages
        text = ""
    if text:
        for kind, lang, pattern in _PATTERNS:
            # Allow combos like "hi there", "thanks a lot", "مرحبا يا" — but nothing else.
            if re.fullmatch(rf"{pattern}( (there|a lot|again|all|today|يا|لك|كثير|اليوم))?", text):
                return REPLIES[kind][lang]

    # Layer 2: no exact match -> classify by meaning (about 20-50 ms, no LLM).
    if ROUTER_ENABLED:
        from router import route
        return route(message)
    return None
