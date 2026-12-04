#!/usr/bin/env bash
# Install umu-launcher (Ubuntu Noble .deb), pinned GE-Proton, and shell environment profile.
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive

GE_PROTON_VERSION="${GE_PROTON_VERSION:-GE-Proton11-14}"
UMU_VERSION="${UMU_VERSION:-1.4.4}"

# 1. Install umu-launcher from official GitHub Ubuntu Noble .deb packages
need_umu=1
if command -v umu-run >/dev/null 2>&1; then
  if umu-run --version 2>/dev/null | grep -q "${UMU_VERSION}"; then
    need_umu=0
  fi
fi

if [ "${need_umu}" = "1" ]; then
  tmp_umu=$(mktemp -d)
  trap 'rm -rf "${tmp_umu}"' EXIT
  base_url="https://github.com/Open-Wine-Components/umu-launcher/releases/download/${UMU_VERSION}"
  curl -fsSL "${base_url}/python3-umu-launcher_${UMU_VERSION}-1_amd64_ubuntu-noble.deb" \
    -o "${tmp_umu}/python3-umu-launcher.deb"
  curl -fsSL "${base_url}/umu-launcher_${UMU_VERSION}-1_all_ubuntu-noble.deb" \
    -o "${tmp_umu}/umu-launcher.deb"
  sudo apt-get install -y --no-install-recommends \
    "${tmp_umu}/python3-umu-launcher.deb" \
    "${tmp_umu}/umu-launcher.deb"
  rm -rf "${tmp_umu}"
  trap - EXIT
fi

command -v umu-run
umu-run --version || true

# 2. Install GE-Proton (resolve 'latest' via redirect header to avoid GitHub API rate limits)
tag="${GE_PROTON_VERSION}"
if [ "${tag}" = "latest" ]; then
  tag=$(curl -fsSI https://github.com/GloriousEggroll/proton-ge-custom/releases/latest \
    | awk -F/ 'tolower($1) ~ /^location/ {print $NF}' | tr -d '\r')
fi

mkdir -p "${HOME}/proton"
proton_dir=$(find "${HOME}/proton" -maxdepth 1 -mindepth 1 -type d -name "${tag}*" | head -n 1 || true)
if [ -z "${proton_dir}" ] || [ ! -f "${proton_dir}/toolmanifest.vdf" ]; then
  curl -fsSL "https://github.com/GloriousEggroll/proton-ge-custom/releases/download/${tag}/${tag}-x86_64.tar.gz" \
    | tar -xz -C "${HOME}/proton"
  proton_dir=$(find "${HOME}/proton" -maxdepth 1 -mindepth 1 -type d -name "${tag}*" | head -n 1 || true)
fi
if [ -z "${proton_dir}" ] || [ ! -f "${proton_dir}/toolmanifest.vdf" ]; then
  echo "ERROR: could not locate toolmanifest.vdf under ${HOME}/proton/${tag}*" >&2
  exit 1
fi
ln -sfn "${proton_dir}" "${HOME}/proton/current"
ls -la "${HOME}/proton/current"

# 3. Write reusable VidyaGym VM environment profile
mkdir -p "${HOME}/.vidyagym-infra" "${HOME}/.vidyagym/prefixes"
cat > "${HOME}/.vidyagym-infra/env.sh" <<'EOF'
export DISPLAY="${DISPLAY:-:0}"
export PROTONPATH="${PROTONPATH:-$HOME/proton/current}"
export VIDYAGYM_PROTON_PREFIXES="${VIDYAGYM_PROTON_PREFIXES:-$HOME/.vidyagym/prefixes}"
export VIDYAGYM_UMU_RUN="${VIDYAGYM_UMU_RUN:-umu-run}"
export PATH="$HOME/vidyagym-venv/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
EOF

for rc in "${HOME}/.bashrc" "${HOME}/.profile"; do
  touch "${rc}"
  if ! grep -Fq '.vidyagym-infra/env.sh' "${rc}"; then
    echo '[ -f "$HOME/.vidyagym-infra/env.sh" ] && source "$HOME/.vidyagym-infra/env.sh"' >> "${rc}"
  fi
done
