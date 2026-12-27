# Image untuk deploy web Cek Buah (Hugging Face Spaces / Render / server Linux biasa).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=3 \
    PORT=7860

# Hugging Face Spaces menjalankan container sebagai user dengan uid 1000
RUN useradd -m -u 1000 user
WORKDIR /app

COPY web/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY --chown=user web/ web/
COPY --chown=user model/ model/
COPY --chown=user reports/ reports/
COPY --chown=user data/demo/ data/demo/

USER user
EXPOSE 7860
CMD gunicorn --chdir web -b 0.0.0.0:${PORT} -w 1 --threads 4 --timeout 120 server:app
