FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 RESTOCK_DB=/data/restock.db
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr fonts-dejavu-core ca-certificates && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-neural.txt ./
RUN pip install --no-cache-dir -r requirements.txt
ARG INSTALL_CNN=0
RUN if [ "$INSTALL_CNN" = "1" ]; then pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu -r requirements-neural.txt; fi
COPY app app
COPY static static
COPY models models
COPY scripts scripts
RUN useradd -m -u 10001 restock && mkdir -p /data && chown -R restock:restock /data /app
USER restock
EXPOSE 8000
CMD ["python","-m","uvicorn","app.main:app","--host","0.0.0.0","--port","8000","--proxy-headers","--forwarded-allow-ips","*"]
