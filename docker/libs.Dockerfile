# The sandbox image for the tasks that allow numpy, pandas, scipy or matplotlib.
ARG BASE=pygrader-cs1:latest
FROM ${BASE}

USER root
COPY docker/libs.lock /tmp/libs.lock

# Only finished builds with a known checksum, so no code of the packages runs while they are installed.
# The libraries' own tests take 98 MB. The list of fonts takes 1.5 s to make, and a read-only container
# would make it every time; the same is true of the compiled modules.
RUN pip install --no-cache-dir --require-hashes --only-binary=:all: --root-user-action=ignore -r /tmp/libs.lock \
    && rm /tmp/libs.lock \
    && find /usr/local/lib/python3.14/site-packages -type d -name tests -prune -exec rm -rf {} + \
    && mkdir -m 755 /opt/matplotlib \
    && MPLCONFIGDIR=/opt/matplotlib python -c "import matplotlib.pyplot" \
    && chmod -R a+rX /opt/matplotlib \
    && (python -m compileall -q -j 0 /usr/local/lib/python3.14/site-packages || true)

USER 10001:10001
