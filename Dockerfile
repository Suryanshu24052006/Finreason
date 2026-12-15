FROM python:3.11-slim

WORKDIR /srv
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
COPY api ./api
RUN pip install --no-cache-dir ".[serve]" \
    && pip install --no-cache-dir llama-cpp-python \
       --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

# Mount the model at /models, e.g. docker run -v $PWD/models:/models -p 8000:8000 finreason
ENV FINREASON_GGUF=/models/finreason-q4_k_m.gguf
EXPOSE 8000
CMD ["uvicorn", "api.main:create_app_from_env", "--factory", "--host", "0.0.0.0", "--port", "8000"]
