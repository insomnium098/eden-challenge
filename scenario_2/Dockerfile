FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Compose services override `command` per stage (run_ingest.py / run_agent.py).
ENTRYPOINT ["python"]
CMD ["scripts/run_agent.py"]
