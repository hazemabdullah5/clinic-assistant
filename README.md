# Ghaf Grove Clinic Assistant

**A bilingual (Arabic / English) AI agent for a healthcare clinic.** It answers patient questions from the clinic's own documents with cited sources, routes emergencies to 998 every time, and books appointments only after the patient confirms. It's deployed on Azure in the UAE North region and can be embedded in any website with one line of code.

> Portfolio project. Ghaf Grove Family Clinic is **fictional**: its doctors, prices, insurers and phone numbers are invented. Don't enter real personal or medical information in the demo.

**Live demo** (password protected; the app sleeps when idle, so the first load can take 1–2 minutes):
- Clinic website with embedded chat widget: `https://clinic-api.wittyforest-9cfef2cb.uaenorth.azurecontainerapps.io`
- API documentation: `https://clinic-api.wittyforest-9cfef2cb.uaenorth.azurecontainerapps.io/docs`
- Streamlit demo: `https://clinic-assistant.wittyforest-9cfef2cb.uaenorth.azurecontainerapps.io`

<!-- Screenshots: save them in docs/ and they will show here -->
![Chat widget on the clinic website](docs/widget.png)

---

## The problem

Clinic reception teams spend much of the day answering the same questions by phone and WhatsApp: opening hours, accepted insurance, how to prepare for a blood test, how to book. Patients in the UAE ask in Arabic and English, often outside working hours. A useful assistant has to:

- answer **only from the clinic's official information**, never invent prices or policies;
- work equally well in **Arabic and English**;
- treat **emergencies** as emergencies (send the patient to 998), never as booking requests;
- **never give medical advice** (diagnosis, doses, interpreting results);
- take actions such as **booking** safely, with the patient in control.

## What it does

| Capability | How |
|---|---|
| Answers questions from clinic documents, with sources | Retrieval over 24 bilingual documents (124 sections); every answer cites its source, e.g. `(Source: EN-05 Fasting tests)` |
| Arabic and English, including Gulf dialect | Multilingual embeddings (`BAAI/bge-m3`) and Arabic text normalization; replies in the patient's language |
| Books appointments | Agent tools: check free slots, then book, with a **human-approval step**: nothing is booked until the patient clicks Confirm |
| Handles emergencies safely | Two-layer emergency detection (keywords + meaning) **always** adds the emergency guidance and a "call 998" instruction, whatever the search returns |
| Refuses medical advice and off-topic requests | Guardrails in the agent's instructions; off-topic messages get an instant polite refusal |
| Fast and cheap for simple messages | Three response paths: small talk and off-topic need **0 LLM calls**, FAQs **1 call**, bookings use the full agent |
| Embeds in any website | REST API (FastAPI) plus a one-line JavaScript chat widget |
| Hands off to staff | `handoff_to_human` tool for complaints, billing disputes or anything the documents can't answer |

## Architecture

```mermaid
flowchart LR
    subgraph Channels
        W[Website chat widget]
        S[Streamlit demo]
    end
    W --> API[FastAPI /chat]
    S --> R
    API --> R{Router}
    R -- greeting / thanks / off-topic --> I[Instant reply<br/>no LLM]
    R -- clinic question or emergency --> A[Agent<br/>LangChain + LangGraph]
    E[Emergency check<br/>keywords + meaning] -. adds 998 guidance .-> A
    A --> L[LLM<br/>Gemini · swappable to Azure OpenAI]
    A --> T1[search_clinic_info]
    A --> T2[check_available_slots]
    A --> T3[book_appointment<br/>needs patient approval]
    A --> T4[handoff_to_human]
    T1 --> V[(Chroma vector DB<br/>bge-m3 embeddings)]
    T2 --> C[(Booking system<br/>mock)]
    T3 --> C
```

**How a message flows:**
1. **Exact patterns** catch obvious small talk (`hi`, `شكرا`, `how are you`) and reply instantly.
2. A **semantic intent router** compares the message's meaning with example phrases. It handles typos and new wording ("How are yo", "شلونك يا صديقي") and politely refuses off-topic requests, all without an LLM call.
3. The **emergency check** flags possible emergencies; the agent then always receives the clinic's emergency section and an instruction to lead with 998.
4. **Auto-retrieval**: the four most relevant document sections are retrieved before the LLM is called, so a typical FAQ needs **one** LLM call instead of two.
5. The **agent** answers from those sections with citations, or uses its tools to search again, check slots, book (after approval) or hand off.

## Results

A 54-question evaluation set (41 English, 13 Arabic) covers facts, conditions (e.g. "Gold plan only"), services not offered, emergencies, medical-advice requests, questions the documents can't answer, off-topic requests and small talk. The scoring script is [`eval/run_eval.py`](eval/run_eval.py).

**Routing, safety and retrieval** (no LLM needed to measure):

| Metric | Baseline (`multilingual-e5-small`) | Final (`bge-m3`, recalibrated router) |
|---|---|---|
| Correct routing (instant vs agent) | 54/54 | **54/54** |
| Right document retrieved (top 4) | 37/41 (90%) | **41/41 (100%)** |
| Emergency questions retrieving the emergency document | 1/4 | **4/4** |
| Emergencies flagged by the safety check | n/a (no check yet) | **4/4** |
| False emergency alarms on other questions | n/a | **0/50** |

What changed between the two columns:
- **The embedding model mattered most.** The small model missed "give birth" (the document says "deliveries") and three emergencies described in everyday language, including one in Arabic. Switching to `bge-m3` fixed all four.
- **Thresholds are model-specific.** After the switch, routing dropped to 50/54, because `bge-m3` produces lower, more spread-out similarity scores. The router now uses per-model thresholds calibrated from real scores, which brought it back to 54/54.
- **Safety shouldn't depend on search.** With `bge-m3`, some emergencies still ranked only 2nd–4th among the search results. The dedicated emergency check guarantees the 998 guidance regardless.

**Answer quality** (facts, citations, language, refusals, LLM-as-judge grading) is measured by the same script in full mode (`python eval/run_eval.py --judge`). That run is the next step; see [Limitations](#limitations-and-next-steps).

> These scores come from a test set that was also used for tuning, so they're optimistic. A held-out set of new, patient-style questions is planned.

## Engineering decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| **Swappable LLM** (`LLM_PROVIDER` = gemini, azure, openai, anthropic) | Clients in the UAE may require Azure OpenAI, a specific vendor, or local models for data sovereignty | One extra abstraction layer (`src/llm.py`) |
| **`bge-m3` embeddings** over `e5-small` | Retrieval 90% → 100%, including all emergencies | About 5× larger; slower embedding on CPU and a bigger container |
| **Chroma** (embedded) for search | Zero setup and millisecond search over 124 sections | Not managed; for production, Azure AI Search would add hybrid keyword + vector search |
| **Auto-retrieval** before the LLM | One LLM call per FAQ instead of two | Each prompt carries about 4 sections of extra context |
| **Semantic router + exact patterns** | Instant, free replies to small talk and off-topic; saves quota | Thresholds need calibrating per embedding model |
| **Keyword + semantic emergency detection** | Safety guidance never depends on retrieval ranking | Keyword lists need maintaining; the semantic layer is kept strict to avoid "call 998" for a rash |
| **Human-in-the-loop booking** (LangGraph interrupt) | The patient explicitly confirms every booking | One extra click |
| **Low Gemini "thinking" level** | Clinic FAQs don't need deep reasoning; much faster replies | Less reasoning on unusually tricky questions |
| **Friendly error handling** | Quota or network errors show a polite message that includes 998, never a stack trace | Errors are logged server-side only |
| **Rate limit + demo password** | A public demo can't drain the LLM quota | In-memory limits (per server); production would use a gateway or Redis |
| **Azure Container Apps, UAE North, scale to zero** | Data stays in the UAE; near-zero idle cost | 1–2 minute cold start after idle |
| **CPU-only PyTorch, model baked into the image** | Smaller image; no 2 GB download at startup | Image rebuild needed when the model changes |

## Tech stack

Python 3.12 · LangChain 1.x / LangGraph · Google Gemini (swappable to Azure OpenAI and others) · sentence-transformers (`BAAI/bge-m3`) · ChromaDB · FastAPI · Streamlit · vanilla JavaScript (Shadow DOM widget) · Docker · Azure Container Apps · Azure Container Registry

## Project structure

```
├── api.py                  REST API (/chat, /chat/confirm, /health) + serves the widget
├── app.py                  Streamlit demo UI
├── web/
│   ├── widget.js           Embeddable chat widget (one script tag)
│   └── index.html          Demo clinic website using the widget
├── src/
│   ├── agent.py            Agent: rules, safety alert, auto-retrieval, booking approval
│   ├── tools.py            search_clinic_info, check_available_slots, book_appointment, handoff_to_human
│   ├── router.py           Semantic intent router + emergency detection
│   ├── quick_replies.py    Exact-pattern instant replies (EN/AR)
│   ├── retriever.py        Vector search over the knowledge base
│   ├── ingest.py           Builds the vector database
│   ├── load_docs.py        Loading, Arabic normalization, section splitting
│   ├── embeddings.py       Embedding model wrapper
│   ├── llm.py              Swappable LLM provider
│   └── clinic_calendar.py  Mock booking system (14 days of slots)
├── data/                   24 bilingual clinic documents (12 EN + 12 AR, paired)
├── eval/
│   ├── test_set.jsonl      54 evaluation questions with expected answers
│   ├── run_eval.py         Scoring: routing, safety, retrieval, facts, citations, language, LLM judge
│   └── results/            Evaluation reports
├── Dockerfile              One image: Streamlit demo or API (APP_MODE=api)
└── requirements.txt
```

## Run it locally

Requires Python 3.12 (some dependencies don't support newer versions yet) and a Gemini API key from [Google AI Studio](https://aistudio.google.com).

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

cp .env.example .env              # then add your GOOGLE_API_KEY
python src/ingest.py              # builds the vector database (first run downloads bge-m3, ~2 GB)

python -m uvicorn api:app --port 8000   # website + widget at http://localhost:8000, API docs at /docs
streamlit run app.py                    # or the Streamlit demo
python src/agent.py                     # or chat in the terminal
```

Evaluate:
```bash
python eval/run_eval.py --retrieval-only   # free: routing, emergency detection, retrieval
python eval/run_eval.py --judge            # full: answers graded too (uses LLM requests)
```

## API

```bash
curl -X POST https://YOUR-API/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "هل تقبلون تأمين فالكون الخطة الفضية؟"}'
```
Example response (shortened):
```json
{
  "conversation_id": "3f2a…",
  "reply": "لا، نقبل تأمين فالكون ميوتشوال للخطة الذهبية فقط. (Source: AR-04 …)",
  "source": "agent",
  "emergency": false,
  "pending_booking": null,
  "seconds": 2.1
}
```
When the agent prepares a booking, `pending_booking` contains the details, and the client calls `POST /chat/confirm` with `{"conversation_id": "…", "approve": true}`. Full interactive docs are at `/docs`.

Add the assistant to any website:
```html
<script src="https://YOUR-API/widget.js" defer></script>
```

## Deploy to Azure

```bash
az acr build --registry <registry> --image clinic-assistant:v2 .
az containerapp up --name clinic-api --resource-group <rg> --environment <env> \
  --image <registry>.azurecr.io/clinic-assistant:v2 --registry-server <registry>.azurecr.io \
  --ingress external --target-port 8000 --env-vars APP_MODE=api
az containerapp secret set --name clinic-api --resource-group <rg> --secrets google-api-key=<key>
az containerapp update --name clinic-api --resource-group <rg> --cpu 2 --memory 4Gi \
  --min-replicas 0 --max-replicas 1 \
  --set-env-vars APP_MODE=api LLM_PROVIDER=gemini GOOGLE_API_KEY=secretref:google-api-key
```

## Limitations and next steps

- **Full answer-quality evaluation.** Run the complete evaluation with LLM grading and publish the scores for facts, citations, language and refusals.
- **Held-out test set** of new, patient-style questions that weren't used for tuning.
- **WhatsApp channel** via the WhatsApp Business Platform, reusing the same `/chat` API.
- **Real booking system.** Replace the mock calendar in `tools.py` with the clinic's scheduling API, and add patient identity verification.
- **Persistent memory and bookings.** Conversations and bookings currently live in memory and in a file inside the container, and reset on restart. Production would use a database.
- **Hybrid search** (vector + keyword), e.g. Azure AI Search, for exact names, prices and codes at larger scale.
- **Monitoring**: question volume, handoff rate, booking success and latency dashboards.
- **Compliance review** for UAE health-data requirements before any real patient use.

## Author

**Hazem Abdullah** · [GitHub @hazemabdullah5](https://github.com/hazemabdullah5) · Abu Dhabi, UAE

I run an AI and Robotics education center in Abu Dhabi. I built this project to show end-to-end AI solution engineering: from understanding a client's problem to a measured, safe, deployed and integrable system.
