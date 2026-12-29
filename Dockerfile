FROM python:3.12.7-slim-bookworm

WORKDIR /app

COPY . /app

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

CMD ["python3", "verifier/verify.py", "check", "solution/reference/collator.py", "reference"]
