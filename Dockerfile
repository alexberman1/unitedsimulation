FROM python:3.11-slim

LABEL maintainer="GeoPersona Authors"
LABEL description="GeoPersona: Census-Conditioned Persona Generation Pipeline"

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    jq \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy project
COPY . /app
WORKDIR /app

# Census API key must be provided at runtime
ENV CENSUS_API_KEY=""
ENV PYTHONUNBUFFERED=1

# Default: run proof of concept
ENTRYPOINT ["python"]
CMD ["run_proof_of_concept.py"]
