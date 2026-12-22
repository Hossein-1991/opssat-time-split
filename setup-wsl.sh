#!/usr/bin/env bash
# One-command setup for Ubuntu on WSL2 (also works on plain Ubuntu).
#   bash setup-wsl.sh
# Installs Nix if it is missing, enables the course's binary cache, runs all
# tests, builds the pipeline and opens the report. Safe to run again.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

say() { printf '\n\033[1m== %s\033[0m\n' "$1"; }
stop() { printf '\n%s\n' "$1" >&2; exit 1; }

cache_url="https://rstats-on-nix.cachix.org"
cache_key="rstats-on-nix.cachix.org-1:vdiiVgocg6WeJrODIqdprZRUrhi1JzhBnXv7aWI6+F0="
nix_profile="/nix/var/nix/profiles/default/etc/profile.d/nix-daemon.sh"

free_gb=$(df --output=avail -BG "$HOME" | tail -1 | tr -dc '0-9')
[ "$free_gb" -ge 15 ] || stop "Only ${free_gb} GB free. The environment needs about 15 GB."
command -v curl >/dev/null || stop "curl is missing. Run: sudo apt install -y curl"

load_nix() {
  # The Nix profile script reads unset variables, so relax `set -u` around it.
  if ! command -v nix >/dev/null && [ -e "$nix_profile" ]; then
    set +u
    # shellcheck source=/dev/null
    . "$nix_profile"
    set -u
  fi
}

load_nix
if ! command -v nix >/dev/null; then
  [ -d /run/systemd/system ] || stop "Nix needs systemd, which is off in this Ubuntu. To switch it on:
  1. Run:  printf '[boot]\nsystemd=true\n' | sudo tee -a /etc/wsl.conf
  2. In PowerShell, run:  wsl --shutdown
  3. Open Ubuntu again and rerun this script."
  say "Installing Nix (asks for your Ubuntu password)"
  curl --proto '=https' --tlsv1.2 -sSf -L https://install.determinate.systems/nix | sh -s -- install --no-confirm
  load_nix
fi
nix --version

export NIX_CONFIG="experimental-features = nix-command flakes"
if [[ "$(nix config show substituters)" != *"$cache_url"* ]]; then
  say "Enabling the rstats-on-nix binary cache (asks for your Ubuntu password)"
  conf=/etc/nix/nix.conf
  if grep -q nix.custom.conf /etc/nix/nix.conf 2>/dev/null; then conf=/etc/nix/nix.custom.conf; fi
  printf '\nextra-substituters = %s\nextra-trusted-public-keys = %s\n' "$cache_url" "$cache_key" \
    | sudo tee -a "$conf" >/dev/null
  if [ -d /run/systemd/system ]; then sudo systemctl restart nix-daemon; fi
fi

in_env() { nix develop --accept-flake-config --command "$@"; }

say "Downloading the environment (several GB the first time)"
in_env t --version

say "Unit tests"
in_env python -B -m pytest -q
in_env Rscript -e 'testthat::test_dir("tests/testthat", stop_on_failure = TRUE)'

say "Building the pipeline (about 25 minutes the first time)"
in_env t run --failfast src/pipeline.t

say "Pipeline tests"
in_env t test

report="$PWD/pipeline-output/report/artifact/report.html"
[ -f "$report" ] || stop "The build finished but the report is missing: $report"
say "Done. Report: $report"
if command -v explorer.exe >/dev/null && command -v wslpath >/dev/null; then
  explorer.exe "$(wslpath -w "$report")" || true  # explorer.exe returns 1 even on success
fi
