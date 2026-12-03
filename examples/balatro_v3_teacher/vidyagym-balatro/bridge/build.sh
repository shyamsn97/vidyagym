#!/bin/sh
# Build the bridge: fetch the pinned Lovely injector (v0.9.0) and lay out a private Lovely mod
# directory that holds only the VidyaGym bridge. Nothing is copied into the game install.
# Usage: sh bridge/build.sh   (run from the package root)
set -eu
LOVELY_VERSION=v0.9.0
OUT=bridge/build
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) ASSET=lovely-aarch64-apple-darwin.tar.gz; SHA=1eea194047eef0a27908f50be1c646571b97917bd597afd1ea0a30feaef68948 ;;
  Darwin-x86_64) ASSET=lovely-x86_64-apple-darwin.tar.gz; SHA= ;;
  *) echo "this bridge supports the macOS build of Balatro only" >&2; exit 1 ;;
esac
mkdir -p "$OUT/cache"
if [ ! -f "$OUT/liblovely.dylib" ]; then
  curl -fsSL -o "$OUT/cache/$ASSET" "https://github.com/ethangreen-dev/lovely-injector/releases/download/$LOVELY_VERSION/$ASSET"
  if [ -n "$SHA" ]; then
    echo "$SHA  $OUT/cache/$ASSET" | shasum -a 256 -c - >/dev/null || { echo "lovely download checksum mismatch" >&2; exit 1; }
  fi
  tar -xzf "$OUT/cache/$ASSET" -C "$OUT/cache"
  cp "$OUT/cache/liblovely.dylib" "$OUT/liblovely.dylib"
fi
rm -rf "$OUT/mods/vidyagym"
mkdir -p "$OUT/mods/vidyagym"
cp bridge/mod/lovely.toml bridge/mod/vidyagym_bridge.lua "$OUT/mods/vidyagym/"
echo "built $OUT (lovely $LOVELY_VERSION, mod dir $OUT/mods)"
