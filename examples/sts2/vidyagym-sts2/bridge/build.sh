#!/bin/sh
# Build the bridge mod against the installed game's own assemblies (macOS or Linux).
# Usage: sh bridge/build.sh [game_dir]   (run from the package root)
set -eu

OS="$(uname -s)"
if [ "$OS" = "Darwin" ]; then
  DEFAULT_GAME_DIR="$HOME/Library/Application Support/Steam/steamapps/common/Slay the Spire 2"
  GAME_DIR="${1:-${STS2_GAME_DIR:-$DEFAULT_GAME_DIR}}"
  case "$(uname -m)" in arm64) ARCH=arm64 ;; *) ARCH=x86_64 ;; esac
  DATA="$GAME_DIR/SlayTheSpire2.app/Contents/Resources/data_sts2_macos_$ARCH"
else
  DEFAULT_GAME_DIR="$HOME/.local/share/Steam/steamapps/common/Slay the Spire 2"
  GAME_DIR="${1:-${STS2_GAME_DIR:-$DEFAULT_GAME_DIR}}"
  DATA="$GAME_DIR/data_sts2_linuxbsd_x86_64"
fi

OUT="bridge/build/vidyagym_sts2"
DOTNET="$(command -v dotnet || true)"
[ -n "$DOTNET" ] || DOTNET="$HOME/.dotnet/dotnet"

# If dotnet SDK is absent on Linux but the cross-platform MSIL mod DLL is already built, reuse it.
if [ ! -x "$DOTNET" ]; then
  if [ -f "$OUT/vidyagym_sts2.dll" ] && [ -f "$OUT/vidyagym_sts2.json" ]; then
    echo "reusing prebuilt cross-platform $OUT (dotnet SDK not installed)"
    exit 0
  fi
  echo "the .NET 9 SDK is required (dotnet not found)" >&2
  exit 1
fi

[ -f "$DATA/sts2.dll" ] || { echo "sts2.dll not found under $DATA" >&2; exit 1; }

rm -rf "$OUT"
mkdir -p "$OUT"
DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 "$DOTNET" build bridge/mod/VidyagymSts2.csproj -c Release \
  -p:STS2DataDir="$DATA" -o bridge/build/obj-out --nologo -v quiet
cp bridge/build/obj-out/vidyagym_sts2.dll "$OUT/"
cp bridge/mod/vidyagym_sts2.json "$OUT/"
echo "built $OUT"
