FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Accept model as build arg
ARG MODEL_FILE
COPY ${MODEL_FILE} /app/model.joblib

# Copy application code
COPY . .

# Expose FastAPI port
EXPOSE 8080

# Run app
CMD ["uvicorn", "demo_log:app", "--host", "0.0.0.0", "--port", "8080"]

