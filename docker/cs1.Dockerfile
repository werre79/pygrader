FROM python:3.14-slim@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604

# Dedicated sandbox UID/GID; keep in sync with pygrader.sandbox.SANDBOX_UID.
# Must differ from the host operator's UID (usually 1000) and from root.
ARG GRADER_UID=10001

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir pytest==9.2.0 \
    && groupadd -g "${GRADER_UID}" grader \
    && useradd -u "${GRADER_UID}" -g "${GRADER_UID}" -m -s /bin/sh grader \
    && mkdir -p /workspace \
    && chown "${GRADER_UID}:${GRADER_UID}" /workspace

# The containers are read-only, so without this Python would compile its library again in each of them.
RUN python -m compileall -q -j 0 /usr/local/lib/python3.14 || true

WORKDIR /workspace
USER ${GRADER_UID}:${GRADER_UID}
