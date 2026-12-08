FROM debian:trixie-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LANG=C.UTF-8 \
    PORT=7860 \
    SCREEN_RESOLUTION=1280x800x24 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_PREFERENCE=only-system

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    python3 \
    python3-tk \
    fontconfig \
    fonts-wqy-zenhei \
    fonts-dejavu-core \
    xvfb \
    openbox \
    x11vnc \
    websockify \
    novnc \
    xauth \
    x11-utils \
    util-linux \
    && fc-cache -f \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user

WORKDIR /app/project

COPY project/pyproject.toml project/uv.lock /app/project/

RUN uv sync --frozen --no-dev --extra research --extra mie \
    && /opt/venv/bin/python -c "import tkinter, numpy, matplotlib, scipy, miepython, PIL; print('Imports OK, Tk:', tkinter.TkVersion)"

COPY project/ /app/project/
COPY web/index.html /app/web/index.html
COPY entrypoint.sh /app/entrypoint.sh

RUN sed -i 's/\r$//' /app/entrypoint.sh \
    && chmod +x /app/entrypoint.sh \
    && ln -sf /usr/share/novnc/app /app/web/app \
    && ln -sf /usr/share/novnc/core /app/web/core \
    && ln -sf /usr/share/novnc/vendor /app/web/vendor \
    && ln -sf /usr/share/novnc/vnc.html /app/web/vnc.html \
    && mkdir -p /data/workspace /app/project/docs /tmp/runtime-user /home/user/.cache/matplotlib \
    && chown -R user:user /app /data /tmp/runtime-user /home/user /opt/venv

USER user
ENV HOME=/home/user \
    XDG_RUNTIME_DIR=/tmp/runtime-user \
    MPLCONFIGDIR=/home/user/.cache/matplotlib \
    PATH="/opt/venv/bin:$PATH"

EXPOSE 7860

ENTRYPOINT ["/app/entrypoint.sh"]
