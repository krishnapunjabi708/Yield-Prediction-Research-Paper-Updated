FROM python:3.10-slim

LABEL maintainer="YOUR_NAME <YOUR_EMAIL>"
LABEL description="Satellite-driven crop yield prediction — BiLSTM model + Streamlit app"

# System dependencies for GDAL / GeoPandas
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgeos-dev \
    libgdal-dev \
    gdal-bin \
    libproj-dev \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Install package in editable mode
RUN pip install --no-cache-dir -e .

# Generate sample data at build time so the container can run without EE
RUN python data/synthetic_generator.py --seed 42 --n_samples 200 --out data/sample_field_data.csv

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "src/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
