# ────────────────────────────────────────────────────────────────────────────
# Build stage: Python 3.11 slim keeps the image lean
# ────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim

# Node.js + npm are required so `npx @github/mcp-server` can be spawned
# inside the container for MCP tool integration.
RUN apt-get update && apt-get install -y --no-install-recommends \
        nodejs \
        npm \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Python dependencies ──────────────────────────────────────────────────────
# Copy only requirements first so Docker can cache this layer separately.
# Re-installing packages is only triggered when requirements.txt changes,
# not on every code edit.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Pre-download the HuggingFace embedding model ─────────────────────────────
# Baking the model weights into the image means zero download time on startup.
# The model is small (~90 MB) and speeds up every subsequent container launch.
RUN python -c "\
from sentence_transformers import SentenceTransformer; \
SentenceTransformer('all-MiniLM-L6-v2')"

# ── Application source ───────────────────────────────────────────────────────
# Copy source last so that code changes don't bust the expensive layers above.
COPY . .

# ── Runtime ─────────────────────────────────────────────────────────────────
EXPOSE 8501

# Health check — Streamlit exposes a lightweight health endpoint
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Run Streamlit bound to all interfaces (required inside Docker)
CMD ["streamlit", "run", "chatbot_frontend.py", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--server.fileWatcherType=none"]
