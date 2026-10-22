# VidyaGym builder sandbox: toolchains for building game bridges, plus any coding agent.
# Games never run here; they run on the host through `vidyagym host serve`.
# Everything is installed outside /home/builder, which is a persistent volume for agent
# logins, config, and caches (a volume would hide anything installed there).
FROM eclipse-temurin:25-jdk-noble

ARG GRADLE_VERSION=9.7.1
ARG NODE_MAJOR=22
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl git jq less procps python3 python3-venv ripgrep unzip zip \
    && curl -fsSL "https://deb.nodesource.com/setup_${NODE_MAJOR}.x" | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL "https://services.gradle.org/distributions/gradle-${GRADLE_VERSION}-bin.zip" -o /tmp/gradle.zip \
    && unzip -q /tmp/gradle.zip -d /opt \
    && ln -s "/opt/gradle-${GRADLE_VERSION}/bin/gradle" /usr/local/bin/gradle \
    && rm /tmp/gradle.zip

RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin INSTALLER_NO_MODIFY_PATH=1 sh

# Default agent. Add others with `vidyagym sandbox shell --install "npm i -g <package>"`.
RUN npm install -g @anthropic-ai/claude-code && npm cache clean --force

RUN useradd --create-home --shell /bin/bash builder \
    && python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir \
        "gymnasium>=1.0" "numpy>=1.26" "pydantic>=2.8" "pyyaml>=6" "typer>=0.12" pytest hatchling \
    && chown -R builder:builder /opt/venv

COPY --chmod=755 entrypoint.sh /usr/local/bin/vidyagym-entrypoint

USER builder
ENV PATH=/opt/venv/bin:$PATH \
    VIRTUAL_ENV=/opt/venv \
    IS_SANDBOX=1 \
    DISABLE_AUTOUPDATER=1 \
    VIDYAGYM_IN_SANDBOX=1
ENTRYPOINT ["/usr/local/bin/vidyagym-entrypoint"]
WORKDIR /workspace
CMD ["bash"]
