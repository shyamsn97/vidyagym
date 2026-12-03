#!/usr/bin/env bash
# Builds the bridge mod against the game's own managed assemblies.
set -euo pipefail
cd "$(dirname "$0")"
for d in "${STS2_MANAGED:-}" \
  "$HOME/.local/share/Steam/steamapps/common/Slay the Spire 2/data_sts2_linuxbsd_x86_64" \
  "$HOME/Library/Application Support/Steam/steamapps/common/Slay the Spire 2/SlayTheSpire2.app/Contents/Resources/data_sts2_macos_arm64" \
  "$HOME/Library/Application Support/Steam/steamapps/common/Slay the Spire 2/data_sts2_macos_arm64"; do
  if [ -n "$d" ] && [ -f "$d/sts2.dll" ]; then MANAGED="$d"; break; fi
done
: "${MANAGED:?cannot find sts2.dll; set STS2_MANAGED}"
export DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1
dotnet build vidyagym_sts2.csproj -c Release -p:GameManaged="$MANAGED" -o out >/dev/null
cp vidyagym_sts2.json out/vidyagym_sts2.json
echo built out/vidyagym_sts2.dll
