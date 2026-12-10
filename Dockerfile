FROM python:3.12-slim

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY lfir lfir
COPY webapp webapp
COPY models models
COPY data data
COPY results results

ENV PORT=8000 \
    LF_DB=/data/lostfound.db \
    UPLOAD_DIR=/data/uploads
RUN mkdir -p /data
VOLUME ["/data"]
EXPOSE 8000

# one worker: the search index is cached in-process; threads handle concurrency
CMD gunicorn -w 1 --threads 4 -b 0.0.0.0:${PORT} --chdir webapp app:app
