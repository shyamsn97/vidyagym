#!/bin/sh
# Build the bridge: fetch the pinned BepInEx 5 (macOS universal) into bridge/build/bepinex and
# compile the plugin against the installed game's own assemblies into its plugins folder.
# Usage: sh bridge/build.sh [game_dir]   (run from the package root; default: Steam's macOS path)
set -eu
GAME_DIR="${1:-${VS_GAME_DIR:-$HOME/Library/Application Support/Steam/steamapps/common/Vampire Survivors}}"
MANAGED="$GAME_DIR/Vampire_Survivors.app/Contents/Resources/Data/Managed"
[ -f "$MANAGED/VampireSurvivors.Runtime.dll" ] || { echo "VampireSurvivors.Runtime.dll not found under $MANAGED" >&2; exit 1; }
DOTNET="$(command -v dotnet || true)"
[ -n "$DOTNET" ] || DOTNET="$HOME/.dotnet/dotnet"
[ -x "$DOTNET" ] || { echo "the .NET SDK (8 or newer) is required (dotnet not found)" >&2; exit 1; }

BEPINEX_VERSION=5.4.23.6
BEPINEX_SHA256=2e711e21f6570da964fce4654b1976500dbe043f61778bce0008500078564638
BEPINEX_URL="https://github.com/BepInEx/BepInEx/releases/download/v$BEPINEX_VERSION/BepInEx_macos_universal_$BEPINEX_VERSION.zip"
ROOT=bridge/build/bepinex
ZIP="bridge/build/BepInEx_macos_universal_$BEPINEX_VERSION.zip"
mkdir -p bridge/build
if [ ! -f "$ZIP" ]; then
  curl -fsSL -o "$ZIP.part" "$BEPINEX_URL"
  mv "$ZIP.part" "$ZIP"
fi
echo "$BEPINEX_SHA256  $ZIP" | shasum -a 256 -c - >/dev/null || { echo "BepInEx download checksum mismatch: $ZIP" >&2; rm -f "$ZIP"; exit 1; }
if [ ! -f "$ROOT/.version" ] || [ "$(cat "$ROOT/.version")" != "$BEPINEX_VERSION" ]; then
  rm -rf "$ROOT"
  mkdir -p "$ROOT"
  unzip -q "$ZIP" -d "$ROOT"
  echo "$BEPINEX_VERSION" > "$ROOT/.version"
fi
mkdir -p "$ROOT/BepInEx/plugins" "$ROOT/BepInEx/config"
# Quiet BepInEx: no console window, logs to BepInEx/LogOutput.log in the package.
cat > "$ROOT/BepInEx/config/BepInEx.cfg" <<'CFG'
[Logging.Console]
Enabled = false
[Logging.Disk]
Enabled = true
WriteUnityLog = true
[Chainloader]
HideManagerGameObject = true
CFG

DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 "$DOTNET" build bridge/mod/VidyagymVS.csproj -c Release \
  -p:VSManagedDir="$MANAGED" -p:BepInExCoreDir="$PWD/$ROOT/BepInEx/core" \
  -o bridge/build/obj-out --nologo -v quiet
cp bridge/build/obj-out/vidyagym_vampire_survivors.dll "$ROOT/BepInEx/plugins/"
echo "built $ROOT/BepInEx/plugins/vidyagym_vampire_survivors.dll"
