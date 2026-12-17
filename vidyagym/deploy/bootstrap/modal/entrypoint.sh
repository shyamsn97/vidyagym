#!/usr/bin/env bash
set -euo pipefail
mkdir -p /root/.fluxbox /root/.vidyagym-infra /root/.vidyagym/prefixes /root/.local/share /root/.steam /tmp/.X11-unix /tmp/runtime-root
chmod 1777 /tmp/.X11-unix
chmod 700 /tmp/runtime-root
export XDG_RUNTIME_DIR="/tmp/runtime-root"

# Mount shared Steam library (`steamapps`, runtime libs) from the Modal Volume while keeping
# mutable per-instance Steam state (`config/`, `logs/`, `userdata/`, `appcache/`, `local.vdf`)
# isolated inside this sandbox so multiple concurrent sandboxes can share one account cleanly
# in Offline Mode without file contention or mutating `/mnt/vidyagym/Steam/config/loginusers.vdf`.
mkdir -p /root/vidyagym-workspaces
if [ -d /mnt/vidyagym ]; then
  mkdir -p /mnt/vidyagym/Steam/steamapps/common
  rm -rf /root/.local/share/Steam
  mkdir -p /root/.local/share/Steam /root/.local/share/Steam/logs
  # Link `steamapps` FIRST so game discovery works immediately even before caches finish staging.
  ln -sfn /mnt/vidyagym/Steam/steamapps /root/.local/share/Steam/steamapps

  shopt -s nullglob dotglob
  for _entry in /mnt/vidyagym/Steam/*; do
    _base="$(basename "$_entry")"
    case "$_base" in
      .|..|.crash|steam.pid|starting|logs|.vg_registry.vdf|steamapps)
        continue
        ;;
      local.vdf)
        cp -a "$_entry" "/root/.local/share/Steam/$_base"
        ;;
      config)
        # Copy only small VDF/config files (~50 KB); skip huge Chromium `htmlcache` (~400 MB).
        mkdir -p /root/.local/share/Steam/config /root/.local/share/Steam/config/htmlcache
        for _cfg in "$_entry"/*; do
          _cfg_base="$(basename "$_cfg")"
          [ "$_cfg_base" = "htmlcache" ] && continue
          cp -a "$_cfg" "/root/.local/share/Steam/config/$_cfg_base" 2>/dev/null || true
        done
        ;;
      appcache)
        # Copy small mutable VDF metadata (~6 MB); symlink read-only `librarycache` (~200 MB).
        mkdir -p /root/.local/share/Steam/appcache
        for _ac in "$_entry"/*; do
          _ac_base="$(basename "$_ac")"
          case "$_ac_base" in
            librarycache|httpcache)
              ln -sfn "$_ac" "/root/.local/share/Steam/appcache/$_ac_base"
              ;;
            *)
              cp -a "$_ac" "/root/.local/share/Steam/appcache/$_ac_base" 2>/dev/null || true
              ;;
          esac
        done
        ;;
      userdata)
        cp -a "$_entry" "/root/.local/share/Steam/$_base" 2>/dev/null || true
        ;;
      steamrt64)
        # Keep the `steam` launcher binary local so `/proc/self/exe` resolves inside this
        # sandbox's `/root/.local/share/Steam` root rather than `/mnt/vidyagym/Steam`.
        mkdir -p /root/.local/share/Steam/steamrt64
        for _rt in "$_entry"/*; do
          _rt_base="$(basename "$_rt")"
          if [ "$_rt_base" = "steam" ] && [ -f "$_rt" ]; then
            cp -a "$_rt" "/root/.local/share/Steam/steamrt64/steam"
          else
            ln -sfn "$_rt" "/root/.local/share/Steam/steamrt64/$_rt_base"
          fi
        done
        ;;
      *)
        ln -sfn "$_entry" "/root/.local/share/Steam/$_base"
        ;;
    esac
  done
  shopt -u nullglob dotglob

  # Enforce Offline Mode on the sandbox-local `loginusers.vdf` copy when enabled (default).
  if [ "${VIDYAGYM_STEAM_OFFLINE:-1}" = "1" ] && [ -f /root/.local/share/Steam/config/loginusers.vdf ]; then
    sed -i -E \
      's/("WantsOfflineMode"[[:space:]]+")0(")/\11\2/g; s/("SkipOfflineModeWarning"[[:space:]]+")0(")/\11\2/g' \
      /root/.local/share/Steam/config/loginusers.vdf
  fi

  ln -sfn /root/.local/share/Steam /root/.steam/steam
  ln -sfn /root/.local/share/Steam /root/.steam/root
  ln -sfn /root/.local/share/Steam/linux64 /root/.steam/sdk64
  ln -sfn /root/.local/share/Steam/linux32 /root/.steam/sdk32
  ln -sfn /root/.local/share/Steam/steamrt64 /root/.steam/bin64
  if [ -f /mnt/vidyagym/Steam/.vg_registry.vdf ] && [ ! -f /root/.steam/registry.vdf ]; then
    cp /mnt/vidyagym/Steam/.vg_registry.vdf /root/.steam/registry.vdf
    chmod 600 /root/.steam/registry.vdf
  fi
fi

cat >/root/.fluxbox/init <<'FBEOF'
session.screen0.toolbar.visible: false
session.screen0.workspaces: 1
session.screen0.windowPlacement: RowSmartPlacement
session.screen0.rootCommand:
FBEOF

cat >/root/.fluxbox/overlay <<'FBEOF'
background: flat
background.color: #111111
FBEOF

Xorg :99 -config /etc/X11/xorg-dummy.conf -noreset \
    +extension GLX +extension RANDR +extension RENDER \
    -logfile /tmp/xorg.log >/tmp/xorg_std.log 2>&1 &

for _ in $(seq 1 30); do
    if [ -S /tmp/.X11-unix/X99 ]; then break; fi
    sleep 0.2
done

export DISPLAY=:99
fluxbox >/tmp/fluxbox.log 2>&1 &
pulseaudio --start --exit-idle-time=-1 >/tmp/pa.log 2>&1 || true
pactl load-module module-null-sink sink_name=vg_null >/dev/null 2>&1 || true
/usr/lib/wine/wineserver64 -p >/dev/null 2>&1 || true

# Auto-start 64-bit Steam in Offline Mode if offline credentials + client are cached on volume
if [ -x /root/.local/share/Steam/steamrt64/steam ] \
   && [ -f /root/.local/share/Steam/local.vdf ] \
   && [ -f /root/.local/share/Steam/config/loginusers.vdf ]; then
  rm -f /root/.steam/steam.pid /root/.steam/starting \
        /root/.local/share/Steam/.crash \
        /root/.local/share/Steam/logs/steamui_login.txt
  _steam_mode_args=()
  if [ "${VIDYAGYM_STEAM_OFFLINE:-1}" = "1" ]; then
    _steam_mode_args+=(-offline)
  fi
  nohup setsid /usr/local/bin/steam -noverifyfiles -nobootstrapupdate -silent "${_steam_mode_args[@]}" -no-browser -nofriendsui -nochatui >/tmp/steam-offline.log 2>&1 </dev/null &
  (
    sleep 15
    for _ in $(seq 1 6); do
      if ps -eo comm=,args= | awk '$1 == "steamwebhelper" && $0 ~ /-steamid=[1-9][0-9]*/ {found=1} END {exit !found}'; then
        break
      fi
      pids=$(ps -eo pid=,comm=,args= | awk '$2 == "steamwebhelper" && $0 ~ /-steamid=0([[:space:]]|$)/ {print $1}')
      if [ -n "$pids" ]; then
        kill -9 $pids 2>/dev/null || true
      fi
      sleep 10
    done
  ) >/tmp/steam-watchdog.log 2>&1 &
fi

exec sleep infinity
