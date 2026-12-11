# Smart Attendance System - custom web front end
# Runs on Hugging Face Spaces (Docker SDK) which expects port 7860.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

# libglib2.0-0 is needed by opencv-python-headless, libgomp1 by scikit-learn.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-app.txt ./
RUN pip install -r requirements-app.txt

# app.py + index.html + styles.css + app.js + classroom.jpg + the saved model
COPY . .

EXPOSE 7860

CMD ["python", "app.py"]
