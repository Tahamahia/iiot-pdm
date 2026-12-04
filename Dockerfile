# One image for every Phase 4 role (controllers, vibration nodes, gateway).
FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[field]"   # editable: the code finds configs/ and data/ under /app
ENV PYTHONUNBUFFERED=1
# data/ and configs/ are mounted at run time (docker-compose.yml)
