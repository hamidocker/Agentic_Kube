# 1. Base Image: Python 3.10 for maximum Ray 2.7.0 stability
FROM python:3.11-slim

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 2. Install runtime dependencies, OpenMP, and build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    procps \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 3. Upgrade packaging tools with pinned setuptools for Ray compatibility
RUN pip install --no-cache-dir --upgrade pip "setuptools<70.0.0,>=65.5.1" wheel

# 4. Copy requirements and install all dependencies in a single layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    apt-get purge -y build-essential && \
    apt-get autoremove -y && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* /root/.cache/pip

# 5. Copy application source code and model weights
COPY . .

# 6. Expose Kubernetes Extender port
EXPOSE 8000

# 7. Start Uvicorn web server
CMD ["uvicorn", "extender:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]