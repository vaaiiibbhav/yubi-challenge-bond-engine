# Python 3.12.16 on Debian, pinned by digest so the build is reproducible.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Every package pinned and hash-checked; wheels only, nothing compiled at build time.
COPY requirements.lock .
RUN pip install --require-hashes --only-binary=:all: -r requirements.lock

COPY pyproject.toml .
COPY src src
COPY tests tests
COPY data data

RUN useradd --uid 10001 --no-create-home app && mkdir out && chown app out
USER app

ENTRYPOINT ["python", "-m", "bond_engine"]
CMD ["all"]
