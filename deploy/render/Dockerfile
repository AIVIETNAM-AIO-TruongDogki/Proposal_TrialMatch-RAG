# Free-tier demo image for Render (512 MB RAM). Build context: repo root.
#   docker build -f deploy/render/Dockerfile -t trialmatch-lite .
#   docker run -p 10000:10000 -e GEMINI_API_KEY_1=... trialmatch-lite
# Retrieval is a live ClinicalTrials.gov search (DEMO_RETRIEVAL=ctgov), not the
# evaluated snapshot pipeline; criterion reasoning and quote verification are
# the same code. Measured peak RSS on one request: ~110 MB.
FROM python:3.12-slim

RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY deploy/render/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=app prompts/ prompts/
COPY --chown=app src/ src/
COPY --chown=app frontend/ frontend/

# FORWARDED_ALLOW_IPS: uvicorn must read the visitor's IP from X-Forwarded-For.
# Without it every visitor has the proxy's IP and shares one hourly limit.
# Render sets this for its Python runtime but not for Docker. The header can be
# forged, so the daily cap stays the real guard on Gemini calls.
ENV FORWARDED_ALLOW_IPS=* \
    DEMO_RETRIEVAL=ctgov \
    DEMO_FRONTEND_DIR=frontend \
    DEMO_QUOTA_PATH=/tmp/demo_quota.json \
    PYTHONUNBUFFERED=1
USER app
EXPOSE 10000
CMD ["sh", "-c", "exec uvicorn src.api.app:app --host 0.0.0.0 --port ${PORT:-10000} --no-access-log"]
