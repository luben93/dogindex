# CPU image. The Python packages come from the list at the top of dogindex.py.
FROM python:3.12-slim-trixie AS deps
COPY dogindex.py /src/
# only the package list, so that a code change does not reinstall everything
RUN sed -n '/^# \/\/\/ script$/,/^# \/\/\/$/p' /src/dogindex.py > /deps.py && grep -q torch /deps.py

FROM python:3.12-slim-trixie
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
# ultralytics pulls in the desktop build of OpenCV, which needs these two libraries
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=deps /deps.py /tmp/deps.py
RUN uv pip install --system --no-cache --torch-backend=cpu -r /tmp/deps.py && rm /tmp/deps.py

WORKDIR /app
COPY dogindex.py dogweb.py dogselect.py dog.sh LICENSE ./
RUN mkdir models work && chown 568:568 models work

ENV DOG_PYTHON=python PYTHONUNBUFFERED=1 HOME=/tmp YOLO_CONFIG_DIR=/tmp YOLO_AUTOINSTALL=false \
    PHOTOS_DIR=/photos WORK_DIR=/app/work PAGE_HOST=0.0.0.0 PAGE_PORT=8766
LABEL org.opencontainers.image.source=https://github.com/luben93/dogindex \
      org.opencontainers.image.licenses=AGPL-3.0-or-later
USER 568:568
EXPOSE 8766
ENTRYPOINT ["./dog.sh"]
CMD ["page"]
