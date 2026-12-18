#!/usr/bin/env sh
set -eu

INSTALL_DIR="${HOME}/.local/bin"
KERN0_HOME="${HOME}/.local/share/kern0"
mkdir -p "${INSTALL_DIR}" "${KERN0_HOME}/libs"

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
if [ -f "${SCRIPT_DIR}/compiler/k0c/Cargo.toml" ]; then
    echo "[Kern0] Building from local repository..."
    cargo build --release --manifest-path "${SCRIPT_DIR}/compiler/k0c/Cargo.toml"
    cp "${SCRIPT_DIR}/compiler/k0c/target/release/k0" "${INSTALL_DIR}/k0"
    cp "${SCRIPT_DIR}/compiler/k0c/target/release/k0c" "${INSTALL_DIR}/k0c"
    chmod +x "${INSTALL_DIR}/k0" "${INSTALL_DIR}/k0c"
    if ls "${SCRIPT_DIR}/libs/"*.k0lib >/dev/null 2>&1; then
        cp "${SCRIPT_DIR}/libs/"*.k0lib "${KERN0_HOME}/libs/"
    fi
else
    echo "[Kern0] Downloading latest Kern0 release..."
    TMP_TAR="$(mktemp)"
    curl -fsSL "https://github.com/magicmagerx/Kernel-Zero/releases/latest/download/kern0-linux-x64.tar.gz" -o "${TMP_TAR}"
    tar -xzf "${TMP_TAR}" -C "${INSTALL_DIR}"
    rm -f "${TMP_TAR}"
fi

echo "[Kern0] Installed k0 and k0c to ${INSTALL_DIR}"
echo "  Quickstart: export KERN0_HOME=\"${KERN0_HOME}\" && k0 init . && k0 mcp ."
