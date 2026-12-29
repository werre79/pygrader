FROM python:3.14-slim@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604

# Dedicated sandbox UID/GID; keep in sync with pygrader.sandbox.SANDBOX_UID.
# Must differ from the host operator's UID (usually 1000) and from root.
ARG GRADER_UID=10001

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HYPOTHESIS_STORAGE_DIRECTORY=/opt/hypothesis

RUN pip install --no-cache-dir pytest==9.2.0 hypothesis==6.179.0 sortedcontainers==2.4.0 \
    && groupadd -g "${GRADER_UID}" grader \
    && useradd -u "${GRADER_UID}" -g "${GRADER_UID}" -m -s /bin/sh grader \
    && mkdir -p /workspace \
    && chown "${GRADER_UID}:${GRADER_UID}" /workspace

# Hypothesis, for the tests of a teacher, makes its tables of letters for two seconds and keeps them in a folder.
# By default this is the folder where the tests run, and a submission can write there. Here nobody can.
RUN python -c "from hypothesis.internal import charmap; charmap.charmap(); charmap.intervals_from_codec('utf-8')" \
    && chmod -R a+rX /opt/hypothesis

# The containers are read-only, so without this Python would compile its library again in each of them.
RUN python -m compileall -q -j 0 /usr/local/lib/python3.14 || true

WORKDIR /workspace
USER ${GRADER_UID}:${GRADER_UID}
