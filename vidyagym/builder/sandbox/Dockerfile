# VidyaGym builder sandbox: toolchains for building game bridges, plus any coding agent.
# Games never run here; they run on the host through `vidyagym host serve`.
# Everything is installed outside /home/builder, which is a persistent volume for agent
# logins, config, and caches (a volume would hide anything installed there).
FROM eclipse-temurin:25-jdk-noble

ARG GRADLE_VERSION=9.7.1
ARG NODE_MAJOR=22
ARG VINEFLOWER_VERSION=1.10.1
ARG CPP2IL_VERSION=2022.1.0-pre-release.19
ENV DEBIAN_FRONTEND=noninteractive

# Core CLI + Tier 1 build & reverse-engineering toolchains (JVM, .NET/Unity, C/C++, Lua).
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        binutils build-essential ca-certificates clang cmake curl dotnet-sdk-8.0 \
        git jq less luajit procps python3 python3-venv ripgrep unzip zip \
    && curl -fsSL "https://deb.nodesource.com/setup_${NODE_MAJOR}.x" | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

# Gradle for JVM / Minecraft / LibGDX / Slay the Spire bridges.
RUN curl -fsSL "https://services.gradle.org/distributions/gradle-${GRADLE_VERSION}-bin.zip" -o /tmp/gradle.zip \
    && unzip -q /tmp/gradle.zip -d /opt \
    && ln -s "/opt/gradle-${GRADLE_VERSION}/bin/gradle" /usr/local/bin/gradle \
    && rm /tmp/gradle.zip

# Vineflower Java/JVM decompiler.
RUN mkdir -p /opt/tools \
    && curl -fsSL "https://github.com/Vineflower/vineflower/releases/download/${VINEFLOWER_VERSION}/vineflower-${VINEFLOWER_VERSION}.jar" \
        -o /opt/tools/vineflower.jar \
    && printf '#!/bin/sh\nexec java -jar /opt/tools/vineflower.jar "$@"\n' > /usr/local/bin/vineflower \
    && chmod 755 /usr/local/bin/vineflower

# .NET / Unity Mono decompiler (`ilspycmd`) and IL2CPP metadata dumper (`Cpp2IL`, x64/arm64).
RUN dotnet tool install --tool-path /usr/local/bin ilspycmd \
    && ARCH="$(dpkg --print-architecture)" \
    && case "$ARCH" in \
        amd64) CPP2IL_ARCH="Linux" ;; \
        arm64) CPP2IL_ARCH="Linux-arm64" ;; \
        *) CPP2IL_ARCH="" ;; \
       esac \
    && if [ -n "$CPP2IL_ARCH" ]; then \
        curl -fsSL "https://github.com/SamboyCoding/Cpp2IL/releases/download/${CPP2IL_VERSION}/Cpp2IL-${CPP2IL_VERSION}-${CPP2IL_ARCH}" \
            -o /usr/local/bin/Cpp2IL \
        && chmod 755 /usr/local/bin/Cpp2IL || true; \
       fi

RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin INSTALLER_NO_MODIFY_PATH=1 sh

# Default agent. Add others with `vidyagym sandbox shell --install "npm i -g <package>"`.
RUN npm install -g @anthropic-ai/claude-code && npm cache clean --force

RUN useradd --create-home --shell /bin/bash builder \
    && python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir \
        "gymnasium>=1.0" "numpy>=1.26" "pydantic>=2.8" "pyyaml>=6" "typer>=0.12" \
        pytest hatchling python-xlib \
    && chown -R builder:builder /opt/venv

COPY --chmod=755 entrypoint.sh /usr/local/bin/vidyagym-entrypoint

USER builder
ENV PATH=/opt/venv/bin:$PATH \
    VIRTUAL_ENV=/opt/venv \
    IS_SANDBOX=1 \
    DISABLE_AUTOUPDATER=1 \
    VIDYAGYM_IN_SANDBOX=1 \
    DOTNET_CLI_TELEMETRY_OPTOUT=1 \
    DOTNET_NOLOGO=1
ENTRYPOINT ["/usr/local/bin/vidyagym-entrypoint"]
WORKDIR /workspace
CMD ["bash"]
