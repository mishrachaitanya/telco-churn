# Base image
FROM python:3.11-slim

WORKDIR /app

# Copy requirements first and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install google-cloud-storage

# Copy app files
COPY . /app

# Download model from GCS (bucket name will be passed as build arg)
ARG GCS_BUCKET
ENV GCS_BUCKET=${GCS_BUCKET}
RUN python -c "from google.cloud import storage; \
client=storage.Client(); \
bucket=client.bucket('${GCS_BUCKET}'); \
bucket.blob('models/model.joblib').download_to_filename('/app/model.joblib')"

EXPOSE 8200
CMD ["uvicorn", "demo_log:app", "--host", "0.0.0.0", "--port", "8200"]

