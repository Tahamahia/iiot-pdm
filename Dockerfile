# One image for every Phase 4 role (controllers, vibration nodes, gateway).
FROM python:3.13-slim
WORKDIR /app
# dependencies first, in their own layer: a code change does not reinstall them
COPY pyproject.toml README.md ./
RUN python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; print('\n'.join(p['dependencies'] + p['optional-dependencies']['field']))" > /tmp/req.txt \
 && pip install --no-cache-dir -r /tmp/req.txt
COPY src ./src
# editable, no deps: the code finds configs/ and data/ (mounted at run time) under /app
RUN pip install --no-cache-dir --no-deps -e .
ENV PYTHONUNBUFFERED=1
