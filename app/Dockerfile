FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 THREADS=8
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
RUN useradd -u 10001 -M app
USER 10001
EXPOSE 8080
CMD exec gunicorn app:app -b 0.0.0.0:8080 -w 1 -k gthread --threads ${THREADS} --keep-alive 0 --timeout 60 --access-logfile -
