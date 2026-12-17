"""
Semantic intent router: decides by MEANING (not exact words) whether a message is
small talk, off-topic, or a real clinic question.

It compares the message's embedding with example phrases for each intent and picks
the closest. Because it works on meaning, it handles typos ("How are yo"), new
phrasings ("how's your day going") and Arabic dialects without extra patterns.

Only small talk and off-topic messages are answered here. Everything else, and
anything uncertain, goes to the agent. When in doubt, the router sends to the agent.

Calibrate on your laptop:
    python src/router.py                      # runs the built-in test messages
    python src/router.py "How are yo"         # shows scores for one message
"""

import os
import sys
from functools import lru_cache

import numpy as np

from embeddings import MODEL_NAME as EMBEDDING_MODEL, embed_queries
from load_docs import is_arabic

# Decision thresholds. Each embedding model has its own similarity scale, so the
# defaults depend on the model (calibrated with `python src/router.py`).
# MIN_SCORE: how similar the message must be to its closest example (cosine similarity).
# MARGIN: how much closer it must be to that intent than to ANY clinic example.
# Override in .env with ROUTER_MIN_SCORE / ROUTER_MARGIN.
_CALIBRATED = {
    "bge-m3": (0.60, 0.08),           # scores lower and more spread out
    "multilingual-e5": (0.84, 0.03),  # scores compressed near the top
}
_default = next((v for k, v in _CALIBRATED.items() if k in EMBEDDING_MODEL.lower()), (0.84, 0.03))
MIN_SCORE = float(os.getenv("ROUTER_MIN_SCORE", _default[0]))
MARGIN = float(os.getenv("ROUTER_MARGIN", _default[1]))

EXAMPLES = {
    "greeting": [
        "hi", "hello", "hey there", "good morning", "good evening", "hello, anyone there?",
        "مرحبا", "أهلا", "السلام عليكم", "صباح الخير", "مساء الخير", "هلا والله",
    ],
    "how_are_you": [
        "how are you", "how are you doing", "how's it going", "how is your day",
        "are you doing well", "hope you're fine", "hi, how are you?",
        "كيف حالك", "كيفك", "شلونك", "شخبارك", "كيف الحال", "عساك بخير", "إن شاء الله تكون بخير",
    ],
    "thanks": [
        "thank you", "thanks a lot", "thanks, that helps", "great, thank you", "appreciate it",
        "perfect thanks", "شكرا", "شكرا جزيلا", "مشكور", "يعطيك العافية", "تسلم", "الله يعطيك العافية",
    ],
    "bye": [
        "bye", "goodbye", "see you later", "that's all, thanks", "have a nice day",
        "مع السلامة", "إلى اللقاء", "في أمان الله", "تصبح على خير",
    ],
    "off_topic": [
        "what's the weather today", "who won the football match", "tell me a joke",
        "write me a poem", "what is the capital of France", "help me with my python code",
        "what is 25 times 4", "recommend a good movie", "what's the news today",
        "translate this sentence to French", "who are you made by", "what is bitcoin price",
        "كيف الطقس اليوم", "من فاز في المباراة", "احكي لي نكتة", "اكتب لي قصيدة",
        "ما هي عاصمة فرنسا", "ساعدني في البرمجة", "اقترح علي فيلم", "ما سعر الذهب اليوم",
    ],
    # Real clinic questions. Many short ones on purpose, so "price?" or "موعد"
    # are never mistaken for small talk.
    "clinic": [
        "what are your opening hours", "are you open on friday", "where is the clinic",
        "do you accept my insurance", "how much is a consultation", "price", "prices",
        "I want to book an appointment", "appointment", "book", "cancel my appointment",
        "which doctors do you have", "doctor", "do you have a dentist", "dermatology",
        "how long should I fast before a blood test", "test results", "insurance",
        "can I get my medicine delivered", "pharmacy", "parking", "do you have a prayer room",
        "I have a fever", "my child is sick", "I have chest pain", "emergency",
        "telemedicine video call", "vaccination", "flu shot", "how are your prices",
        "ما هي ساعات العمل", "هل أنتم مفتوحون يوم الجمعة", "أين تقع العيادة", "هل تقبلون التأمين",
        "كم سعر الاستشارة", "سعر", "أريد حجز موعد", "موعد", "إلغاء الموعد", "دكتور", "طبيب أسنان",
        "كم ساعة أصوم قبل التحليل", "نتائج التحاليل", "توصيل الأدوية", "صيدلية", "مواقف السيارات",
        "عندي حرارة", "ابني مريض", "ألم في الصدر", "طوارئ", "استشارة عن بعد", "تطعيم",
    ],
}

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
    "off_topic": {
        "en": "Sorry, I can only help with questions about Ghaf Grove Family Clinic, such as "
              "our services, hours, insurance, test preparation or booking an appointment.",
        "ar": "عذرًا، يمكنني المساعدة فقط في الأسئلة المتعلقة بعيادة غاف غروف العائلية، مثل "
              "خدماتنا وساعات العمل والتأمين والاستعداد للفحوصات أو حجز موعد.",
    },
}


@lru_cache(maxsize=1)
def _example_vectors():
    labels, texts = [], []
    for intent, examples in EXAMPLES.items():
        labels += [intent] * len(examples)
        texts += examples
    return np.array(labels), np.asarray(embed_queries(texts))


def classify(message: str) -> dict:
    """Return the best intent, its score, and the best score per intent."""
    labels, vectors = _example_vectors()
    sims = vectors @ np.asarray(embed_queries([message])[0])  # cosine (vectors are normalized)
    per_intent = {i: float(sims[labels == i].max()) for i in EXAMPLES}
    best = max(per_intent, key=per_intent.get)
    return {"intent": best, "score": per_intent[best], "scores": per_intent}


def route(message: str) -> str | None:
    """Return a fixed reply for small talk / off-topic, or None to send to the agent."""
    if len(message) > 120:  # long messages always go to the agent
        return None
    result = classify(message)
    intent, score = result["intent"], result["score"]
    if intent == "clinic":
        return None
    if score < MIN_SCORE or score - result["scores"]["clinic"] < MARGIN:
        return None  # not confident enough: let the agent decide
    return REPLIES[intent]["ar" if is_arabic(message) else "en"]


def warm_up() -> None:
    _example_vectors()


TEST_MESSAGES = [
    # should be answered instantly
    "How are yo", "how r u doin", "hows ur day", "hii", "helo", "thnx", "kifak", "كيفك اليوم",
    "شلونك يا صديقي", "مشكوووور", "what's the weather in Dubai", "tell me a joke", "من فاز امس",
    # must go to the agent
    "how are you open on friday", "how are your prices", "price?", "موعد", "hi I need a dentist",
    "I have a headache", "can I bring my kid", "كيف احجز موعد", "عندي ألم في البطن",
]

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    messages = sys.argv[1:] or TEST_MESSAGES
    print(f"Embedding model: {EMBEDDING_MODEL}  MIN_SCORE={MIN_SCORE}  MARGIN={MARGIN}\n")
    for m in messages:
        r = classify(m)
        decision = "INSTANT" if route(m) else "agent"
        top3 = sorted(r["scores"].items(), key=lambda kv: -kv[1])[:3]
        detail = "  ".join(f"{k}={v:.3f}" for k, v in top3)
        print(f"{m!r:34} -> {decision:8} | {detail}")
