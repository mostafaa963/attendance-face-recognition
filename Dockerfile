# Smart Attendance System - custom web front end
#
# Portable container for any Docker host (Render, Koyeb, Railway, Fly, a VPS,
# or Hugging Face Spaces' Docker SDK). The server listens on $PORT when the
# platform provides one, and on 7860 otherwise (Hugging Face's default).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# libglib2.0-0 is needed by opencv-python-headless, libgomp1 by scikit-learn.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-app.txt ./
RUN pip install -r requirements-app.txt

# app.py + index.html + styles.css + app.js + classroom.jpg + the saved model
COPY . .

# Documentation only: the app binds to $PORT, falling back to 7860.
EXPOSE 7860

# app.py reads PORT itself, so the same image works on any platform.
CMD ["python", "app.py"]
