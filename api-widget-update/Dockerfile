# Container image for the Ghaf Grove clinic assistant (Streamlit demo + REST API).
# Azure builds this in the cloud with:  az containerapp up --source .

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf_cache \
    EMBEDDING_MODEL=BAAI/bge-m3

WORKDIR /app

# CPU-only PyTorch: the default build includes GPU libraries (several GB) that
# Container Apps (CPU) can't use.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src ./src
COPY data ./data
COPY web ./web
COPY app.py api.py ./

# Download the embedding model and build the search database now (at build time),
# so the app doesn't download 2 GB every time it starts.
RUN python src/ingest.py

EXPOSE 8501 8000

# One image, two apps. APP_MODE=api starts the REST API + website widget (port 8000);
# anything else starts the Streamlit demo (port 8501).
CMD ["sh", "-c", "if [ \"$APP_MODE\" = api ]; then exec uvicorn api:app --host 0.0.0.0 --port 8000; else exec streamlit run app.py --server.port=8501 --server.address=0.0.0.0 --server.headless=true --browser.gatherUsageStats=false; fi"]
