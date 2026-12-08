FROM debian:bookworm-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LANG=C.UTF-8 \
    PORT=7860 \
    SCREEN_RESOLUTION=1440x900x24 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_PREFERENCE=only-managed

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    xvfb \
    openbox \
    x11vnc \
    websockify \
    novnc \
    xauth \
    x11-utils \
    util-linux \
    libx11-6 \
    libxext6 \
    libxrender1 \
    libxft2 \
    libfontconfig1 \
    libfreetype6 \
    fonts-wqy-zenhei \
    fonts-dejavu-core \
    xfonts-base \
    xfonts-wqy \
    xfonts-unifont \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user

WORKDIR /app/project

COPY project/pyproject.toml project/uv.lock /app/project/

RUN uv python install 3.13 \
    && uv sync --frozen --no-dev --extra research --extra mie \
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
    && chown -R user:user /app /data /tmp/runtime-user /home/user /opt/python /opt/venv

USER user
ENV HOME=/home/user \
    XDG_RUNTIME_DIR=/tmp/runtime-user \
    MPLCONFIGDIR=/home/user/.cache/matplotlib \
    PATH="/opt/venv/bin:$PATH"

EXPOSE 7860

ENTRYPOINT ["/app/entrypoint.sh"]
