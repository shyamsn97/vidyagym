#!/usr/bin/env bash
# Install uv, Rust (when building vidyagym-capture), core vidyagym, and vidyagym-capture.
set -euxo pipefail

VIDYAGYM_INSTALL_MODE="${VIDYAGYM_INSTALL_MODE:-local}"
VIDYAGYM_GIT_URL="${VIDYAGYM_GIT_URL:-git+https://github.com/shyamsn97/vidyagym.git}"
VIDYAGYM_PIP_SPEC="${VIDYAGYM_PIP_SPEC:-vidyagym}"
VIDYAGYM_INSTALL_CAPTURE="${VIDYAGYM_INSTALL_CAPTURE:-1}"
VIDYAGYM_SRC_DIR="${HOME}/vidyagym-src"
VENV_DIR="${HOME}/vidyagym-venv"

export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"

# 1. Install uv
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="${HOME}/.local/bin:${PATH}"
uv --version

# 2. Create isolated Python 3.11 venv for vidyagym
if [ ! -x "${VENV_DIR}/bin/python" ]; then
  uv venv --python 3.11 "${VENV_DIR}"
fi
VENV_PY="${VENV_DIR}/bin/python"

# 3. Install core vidyagym
case "${VIDYAGYM_INSTALL_MODE}" in
  local)
    if [ ! -f "${VIDYAGYM_SRC_DIR}/pyproject.toml" ]; then
      echo "ERROR: expected synced vidyagym source at ${VIDYAGYM_SRC_DIR}" >&2
      exit 1
    fi
    uv pip install --python "${VENV_PY}" -e "${VIDYAGYM_SRC_DIR}"
    ;;
  git)
    uv pip install --python "${VENV_PY}" "${VIDYAGYM_GIT_URL}"
    ;;
  pypi)
    uv pip install --python "${VENV_PY}" "${VIDYAGYM_PIP_SPEC}"
    ;;
  *)
    echo "ERROR: unknown VIDYAGYM_INSTALL_MODE=${VIDYAGYM_INSTALL_MODE}" >&2
    exit 1
    ;;
esac

# 4. Install vidyagym-capture (Rust PyO3 + xcap extension)
if [ "${VIDYAGYM_INSTALL_CAPTURE}" = "1" ]; then
  if [ "${VIDYAGYM_INSTALL_MODE}" = "local" ] && [ -f "${VIDYAGYM_SRC_DIR}/capture/Cargo.toml" ]; then
    if ! command -v cargo >/dev/null 2>&1; then
      curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
      export PATH="${HOME}/.cargo/bin:${PATH}"
    fi
    uv pip install --python "${VENV_PY}" "${VIDYAGYM_SRC_DIR}/capture"
  else
    uv pip install --python "${VENV_PY}" vidyagym-capture
  fi
fi

# 5. Verify installation
"${VENV_DIR}/bin/vidyagym" --help >/dev/null
if [ "${VIDYAGYM_INSTALL_CAPTURE}" = "1" ]; then
  "${VENV_PY}" -c "import vidyagym_capture; print('vidyagym_capture loaded OK')"
fi
