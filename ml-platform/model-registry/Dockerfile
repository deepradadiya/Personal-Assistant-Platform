FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Install MLflow and dependencies
RUN pip install mlflow==2.8.1 psycopg2-binary==2.9.9

# Copy application code
COPY . .

# Create artifact directory
RUN mkdir -p /tmp/mlflow-artifacts

# Expose port
EXPOSE 5000

# Run MLflow server
CMD ["python", "main.py"]