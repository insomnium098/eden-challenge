# Frontend image. Build context is the scenario_2 root so the image carries the full
# scenario_2 codebase (agent + stores, on PYTHONPATH=/app) alongside the Dash UI deps.
#   cd scenario_2 && docker compose build frontend
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

# scenario_2 deps (langgraph / langchain-anthropic / psycopg / ...) + the Dash UI deps.
COPY requirements.txt ./requirements.txt
COPY frontend/requirements.txt ./frontend-requirements.txt
RUN pip install --no-cache-dir -r requirements.txt -r frontend-requirements.txt

COPY . .

EXPOSE 8050

ENTRYPOINT ["python"]
CMD ["frontend/app.py"]
