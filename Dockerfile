# SmartVision dashboard in a container: docker build -t smartvision . && docker run -p 8501:8501 smartvision
# Model files are downloaded on first use into /cache (mount a volume there to keep them between runs).
FROM python:3.12-slim
WORKDIR /app
ENV SMARTVISION_CACHE=/cache PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY app.py .
RUN useradd --create-home app && mkdir -p /cache && chown app /cache
USER app
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--browser.gatherUsageStats=false"]
