FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=en_US.UTF-8 \
    LC_ALL=en_US.UTF-8 \
    NVIDIA_DRIVER_CAPABILITIES=all \
    DISPLAY=:99 \
    XDG_RUNTIME_DIR=/tmp/runtime-root \
    VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json \
    VG_X11_SHM_WSI=1 \
    VG_MODAL_SANDBOX=1 \
    VIDYAGYM_STEAM_OFFLINE=1 \
    WINEPREFIX=/opt/wp64 \
    WINEARCH=win64 \
    WINEESYNC=0 \
    WINEFSYNC=0 \
    WINEDLLOVERRIDES="winemenubuilder.exe=d;d3d12,d3d12core,d3d11,d3d10core,d3d9,dxgi=n,b;mscoree,mshtml=" \
    VIDYAGYM_UMU_RUN=/usr/local/bin/umu-run \
    VIDYAGYM_PROTON_PREFIXES=/root/.vidyagym/prefixes

ARG DXVK_VERSION=2.6.1
ARG VKD3D_VERSION=2.14.1
ARG GE_PROTON_VERSION=GE-Proton9-27

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc curl ca-certificates git unzip zstd pkg-config \
    libvulkan-dev libvulkan1 vulkan-tools \
    libxcb1-dev libxcb-shm0-dev libxcb-randr0-dev libx11-dev libx11-xcb-dev \
    xserver-xorg-core xserver-xorg-video-dummy x11-xserver-utils x11-utils fluxbox \
    pulseaudio pulseaudio-utils mesa-utils libgl1 libegl1 libgles2 \
    libwayland-dev libgbm-dev libdrm-dev libegl-dev libgl-dev libpipewire-0.3-dev \
    libclang-dev imagemagick ffmpeg lsof xdotool \
    libgtk2.0-0t64 libxcb-res0 libopenal1 libnm0 libibus-1.0-5 libnss3 libnspr4 \
    libasound2t64 libatk1.0-0t64 libatk-bridge2.0-0t64 libcups2t64 libxkbcommon0 \
    libxtst6 libfreetype6 locales wine64 mingw-w64 \
    && sed -i 's/^# *en_US.UTF-8 UTF-8/en_US.UTF-8 UTF-8/' /etc/locale.gen \
    && locale-gen en_US.UTF-8 \
    && rm -rf /var/lib/apt/lists/*

# Userspace Vulkan X11 SHM WSI layer + gVisor shims
COPY wsi/vg_wsi_x11.c /usr/local/src/vg_wsi_x11.c
COPY wsi/VkLayer_vg_x11_shm.json /etc/vulkan/implicit_layer.d/VkLayer_vg_x11_shm.json
COPY modal/vg_gvisor_pipe2.c /usr/local/src/vg_gvisor_pipe2.c
COPY modal/vg_gvisor_segv.c /usr/local/src/vg_gvisor_segv.c

RUN gcc -O3 -shared -fPIC -Wall -Wextra /usr/local/src/vg_wsi_x11.c \
      -o /usr/local/lib/libVkLayer_vg_x11_shm.so -lxcb -lxcb-shm -lX11 -lX11-xcb -lpthread -ldl \
    && gcc -O2 -shared -fPIC /usr/local/src/vg_gvisor_pipe2.c -o /usr/local/lib/libvg_gvisor_pipe2.so -ldl \
    && gcc -O2 -shared -fPIC /usr/local/src/vg_gvisor_segv.c -o /usr/local/lib/libvg_gvisor_segv.so -ldl \
    && mkdir -p /root/.vidyagym-infra /tmp/runtime-root && chmod 700 /tmp/runtime-root

# Wine64 + DXVK + vkd3d-proton + GE-Proton for 64-bit Windows Direct3D 9/10/11/12 titles
RUN curl -fsSL "https://github.com/doitsujin/dxvk/releases/download/v${DXVK_VERSION}/dxvk-${DXVK_VERSION}.tar.gz" -o /opt/dxvk.tar.gz \
    && tar -xzf /opt/dxvk.tar.gz -C /opt && rm /opt/dxvk.tar.gz \
    && curl -fsSL "https://github.com/HansKristian-Work/vkd3d-proton/releases/download/v${VKD3D_VERSION}/vkd3d-proton-${VKD3D_VERSION}.tar.zst" -o /opt/vkd3d.tar.zst \
    && tar --zstd -xf /opt/vkd3d.tar.zst -C /opt && rm /opt/vkd3d.tar.zst \
    && (WINEPREFIX=/opt/wp64 WINEARCH=win64 WINEESYNC=0 WINEFSYNC=0 WINEDLLOVERRIDES=mscoree,mshtml= WINEDEBUG=-all \
        /usr/lib/wine/wine64 wineboot --init && sleep 5 && wineserver -k || true) \
    && cp /opt/dxvk-${DXVK_VERSION}/x64/*.dll /opt/wp64/drive_c/windows/system32/ \
    && cp /opt/vkd3d-proton-${VKD3D_VERSION}/x64/*.dll /opt/wp64/drive_c/windows/system32/ \
    && mkdir -p /opt/ge-proton /opt/ge-compat /root/.local/share/Steam \
    && curl -fsSL "https://github.com/GloriousEggroll/proton-ge-custom/releases/download/${GE_PROTON_VERSION}/${GE_PROTON_VERSION}.tar.gz" -o /opt/ge-proton.tar.gz \
    && tar -xzf /opt/ge-proton.tar.gz --strip-components=1 -C /opt/ge-proton && rm /opt/ge-proton.tar.gz \
    && (STEAM_COMPAT_CLIENT_INSTALL_PATH=/root/.local/share/Steam STEAM_COMPAT_DATA_PATH=/opt/ge-compat \
        PROTON_NO_ESYNC=1 PROTON_NO_FSYNC=1 LD_PRELOAD=/usr/local/lib/libvg_gvisor_segv.so \
        /opt/ge-proton/proton run cmd /c exit 0 || true)

# Headless Xorg config & runtime launcher/entrypoint scripts (kept last for fast layer caching)
COPY modal/xorg-dummy.conf /etc/X11/xorg-dummy.conf
COPY modal/umu-run /usr/local/bin/umu-run
COPY modal/steam-shim /usr/local/bin/steam
COPY modal/env.sh /root/.vidyagym-infra/env.sh
COPY modal/entrypoint.sh /usr/local/bin/vg-modal-entrypoint
RUN chmod +x /usr/local/bin/umu-run /usr/local/bin/steam /usr/local/bin/vg-modal-entrypoint
