FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements-ml.txt
COPY backend backend
COPY ml ml
COPY dist dist
RUN useradd -m medfusion && mkdir -p /app/.state /app/checkpoints && chown -R medfusion:medfusion /app/.state /app/checkpoints
USER medfusion
EXPOSE 8000
CMD ["uvicorn","backend.app:app","--host","0.0.0.0","--port","8000"]
