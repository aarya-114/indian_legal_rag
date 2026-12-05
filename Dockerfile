FROM python:3.11.9-slim

WORKDIR /app
ENV HF_HOME=/models/huggingface

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY frontend/ ./frontend/

ENV PYTHONPATH=/app
EXPOSE 8000

CMD ["python", "-m", "src.secrets_bootstrap"]