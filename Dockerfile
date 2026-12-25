FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 DATA_DIR=/data
COPY requirements.txt .
RUN pip install --no-cache-dir -U -r requirements.txt
COPY fight_v8.py .
CMD ["python", "fight_v8.py"]
