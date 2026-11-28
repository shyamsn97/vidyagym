#!/bin/sh
# Build the bridge mod against the installed game's own assemblies.
# Usage: sh bridge/build.sh [game_dir]   (run from the package root; default: Steam's macOS path)
set -eu
GAME_DIR="${1:-${STS2_GAME_DIR:-$HOME/Library/Application Support/Steam/steamapps/common/Slay the Spire 2}}"
case "$(uname -m)" in arm64) ARCH=arm64 ;; *) ARCH=x86_64 ;; esac
DATA="$GAME_DIR/SlayTheSpire2.app/Contents/Resources/data_sts2_macos_$ARCH"
[ -f "$DATA/sts2.dll" ] || { echo "sts2.dll not found under $DATA" >&2; exit 1; }
DOTNET="$(command -v dotnet || true)"
[ -n "$DOTNET" ] || DOTNET="$HOME/.dotnet/dotnet"
[ -x "$DOTNET" ] || { echo "the .NET 9 SDK is required (dotnet not found)" >&2; exit 1; }
OUT="bridge/build/vidyagym_sts2"
rm -rf "$OUT"
mkdir -p "$OUT"
DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 "$DOTNET" build bridge/mod/VidyagymSts2.csproj -c Release \
  -p:STS2DataDir="$DATA" -o bridge/build/obj-out --nologo -v quiet
cp bridge/build/obj-out/vidyagym_sts2.dll "$OUT/"
cp bridge/mod/vidyagym_sts2.json "$OUT/"
echo "built $OUT"
