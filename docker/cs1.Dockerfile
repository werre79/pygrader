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

# Trusted result-channel plugin (loaded via `-p pygrader_report_channel`). Installed into
# site-packages so it resolves regardless of PYTHONPATH and cannot be shadowed by a submission
# on /workspace/submission (ingest also rejects that module name). Root-owned, world-readable.
COPY src/pygrader/pygrader_report_channel.py /tmp/pygrader_report_channel.py
RUN python -c "import os, shutil, sysconfig; dst = sysconfig.get_path('purelib'); shutil.copy('/tmp/pygrader_report_channel.py', os.path.join(dst, 'pygrader_report_channel.py')); os.remove('/tmp/pygrader_report_channel.py')"

WORKDIR /workspace
USER ${GRADER_UID}:${GRADER_UID}
