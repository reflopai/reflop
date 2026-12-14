#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# reFLOP installer: downloads a release from GitHub, verifies the release
# signature on checksums.txt (ssh-keygen -Y verify, OpenSSH 8.1 or newer)
# and the SHA-256 checksum, and installs it. Adapted from recom's installer
# (ADR-007).
#
#   Guest machine (macOS or Linux), the reflop client:
#     curl -fsSL https://reflop.ai/install.sh | sh
#   (The client is also on PyPI: `uv add reflop` or `pip install reflop` in your
#   project, `uv tool install reflop` for the command alone.)
#
#   Owner machine (Linux, the one with the GPU), reflopd:
#     curl -fsSL https://reflop.ai/install.sh | sh -s -- --server
#
# Options:
#   --server            install reflopd instead of the client
#   --client            install the client (default)
#   --version vX.Y.Z    install a specific release (default: latest), or a
#                       pre-release such as v0.9.0-rc1
#
# Environment:
#   REFLOP_VERSION      same as --version
#   REFLOP_INSTALL_DIR  where reflopd (or the reflop command) goes (default: ~/.local/bin)
#   REFLOP_PYTHON       Python for the client: a venv's Python gets the client
#                       installed into that venv; any other Python makes the
#                       private venv ~/.local/share/reflop/client-venv
#                       (default: the active venv, else a uv tool, else python3)
#
# Nothing here needs root. sudo is used only if REFLOP_INSTALL_DIR names a
# directory you cannot write to.

set -eu

REPO="reflopai/reflop"
BASE_URL="https://github.com/${REPO}/releases"

# Release signing keys (principal, then key). The same list is in reflopd
# (selfupdate.ReleaseKeys) and the Python client (update.RELEASE_KEYS).
RELEASE_SIGNERS='reflop-release ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIKqs9C0dx4nGfqCL1Vw0hgwleOGNaDOPYyMBCwYU3lsW reflop-release'

# Release tags: vX.Y.Z, or a pre-release vX.Y.Z-aN, -bN or -rcN. release.yml
# refuses any other tag; pypi.yml and the client's update.TAG use the same
# pattern (ADR-148).
TAG_RE='v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-(a|b|rc)(0|[1-9][0-9]*))?'

say() { printf 'reflop-install: %s\n' "$*" >&2; }
die() { say "error: $*"; exit 1; }
has() { command -v "$1" >/dev/null 2>&1; }

# curl's --proto '=https' also refuses a redirect to plain http. GNU Wget 1.x
# cannot refuse one for a single file (its --https-only covers recursion
# only); Wget2 can, with --https-enforce=hard. Either way the signature and
# SHA-256 checks below are what make a download trustworthy.
wget_https() {
	if wget --version 2>/dev/null | head -n 1 | grep -q 'Wget2'; then
		printf '%s\n' '--https-enforce=hard'
	else
		printf '%s\n' '--https-only'
	fi
}

download() { # url dest
	if has curl; then
		curl -fsSL --proto '=https' --tlsv1.2 -o "$2" "$1"
	elif has wget; then
		wget -q "$(wget_https)" -O "$2" "$1"
	else
		die "curl or wget is required"
	fi
}

latest_tag() {
	# github.com/<repo>/releases/latest redirects to .../releases/tag/<tag>;
	# following the redirect avoids the rate-limited GitHub API.
	if has curl; then
		url=$(curl -fsSLI --proto '=https' -o /dev/null -w '%{url_effective}' "${BASE_URL}/latest" || true)
	else
		url=$(wget -q "$(wget_https)" --spider -S "${BASE_URL}/latest" 2>&1 | sed -n 's/^ *[Ll]ocation: *//p' | tail -n 1)
	fi
	tag=${url##*/}
	tag=$(printf '%s' "$tag" | tr -d '\r')
	case "$tag" in
		v[0-9]*) printf '%s\n' "$tag" ;;
		*) die "could not find a published reflop release (got '${url}'); set REFLOP_VERSION, or build from source (see README)" ;;
	esac
}

sha256_of() {
	if has sha256sum; then
		sha256sum "$1" | cut -d ' ' -f 1
	elif has shasum; then
		shasum -a 256 "$1" | cut -d ' ' -f 1
	else
		die "sha256sum or shasum is required to verify the download"
	fi
}

verify_signature() { # sums sig
	# Every release since 0.1.6 signs checksums.txt with an offline key.
	has ssh-keygen || die "ssh-keygen (OpenSSH) is required to verify the release signature; install openssh-client"
	printf '%s\n' "$RELEASE_SIGNERS" > "$tmp/allowed_signers"
	if ! ssh-keygen -Y verify -f "$tmp/allowed_signers" -I reflop-release -n reflop-release \
		-s "$2" < "$1" > "$tmp/sigcheck" 2>&1; then
		cat "$tmp/sigcheck" >&2
		die "the signature on checksums.txt for ${tag} did not verify (releases before v0.1.6 are unsigned; OpenSSH 8.1+ is needed)"
	fi
}

verify() { # file name sums
	want=$(awk -v f="$2" '$2 == f || $2 == "*"f { print $1 }' "$3")
	[ -n "$want" ] || die "$2 is not listed in checksums.txt"
	got=$(sha256_of "$1")
	[ "$want" = "$got" ] || die "checksum mismatch for $2: expected ${want}, got ${got}"
}

detect_platform() {
	case "$(uname -s)" in
		Darwin) os=darwin ;;
		Linux) os=linux ;;
		*) die "unsupported OS: $(uname -s) (reflop supports macOS and Linux)" ;;
	esac
	case "$(uname -m)" in
		x86_64 | amd64) arch=amd64 ;;
		arm64 | aarch64) arch=arm64 ;;
		*) die "unsupported architecture: $(uname -m) (amd64 and arm64 are supported)" ;;
	esac
}

install_file() { # src dir name allow_sudo
	if [ -d "$2" ] && [ -w "$2" ]; then
		install -m 0755 "$1" "$2/$3"
	elif [ ! -e "$2" ] && mkdir -p "$2" 2>/dev/null; then
		install -m 0755 "$1" "$2/$3"
	elif [ "$4" = yes ] && has sudo; then
		say "installing to $2 requires sudo"
		sudo mkdir -p "$2"
		sudo install -m 0755 "$1" "$2/$3"
	else
		return 1
	fi
}

path_hint() { # dir
	case ":${PATH}:" in *":$1:"*) return ;; esac
	# The tildes below are printed for the user to read, not expanded.
	# shellcheck disable=SC2088
	case "${SHELL:-}" in
		*/zsh) rc='~/.zshrc' ;;
		*/bash) if [ "$os" = darwin ]; then rc='~/.bash_profile'; else rc='~/.bashrc'; fi ;;
		*/fish) say "note: $1 is not on your PATH; add it with: fish_add_path $1"; return ;;
		*) rc='your shell profile' ;;
	esac
	say "note: $1 is not on your PATH; add this line to ${rc} and open a new shell:"
	say "  export PATH=\"$1:\$PATH\""
}

target_dir() {
	if [ -n "${REFLOP_INSTALL_DIR:-}" ]; then
		dir=$REFLOP_INSTALL_DIR
		allow_sudo=yes
	else
		[ -n "${HOME:-}" ] || die "HOME is not set; set REFLOP_INSTALL_DIR"
		dir="${HOME}/.local/bin"
		allow_sudo=no
	fi
}

install_server() {
	[ "$os" = linux ] || die "reflopd runs on Linux (the machine with the GPU); on this machine install the client instead"
	archive="reflopd_${version}_${os}_${arch}.tar.gz"
	say "installing reflopd ${tag} (${os}/${arch})"
	download "${BASE_URL}/download/${tag}/${archive}" "$tmp/$archive" || die "download failed: ${archive}"
	verify "$tmp/$archive" "$archive" "$tmp/checksums.txt"
	say "checksum verified"
	tar -xzf "$tmp/$archive" -C "$tmp" reflopd
	[ -f "$tmp/reflopd" ] || die "the archive did not contain reflopd"
	target_dir
	install_file "$tmp/reflopd" "$dir" reflopd "$allow_sudo" || die "cannot write to ${dir}; set REFLOP_INSTALL_DIR"
	say "installed ${dir}/reflopd"
	"${dir}/reflopd" version >&2 || true
	path_hint "$dir"
	if ! [ -e /proc/driver/nvidia/version ] && ! [ -e /dev/dxg ]; then
		say "note: no NVIDIA driver found; reflopd will serve this machine's CPU only"
	fi
	say "next: reflopd up      (rootless; fetches the pinned runtime, runs a self-test, prints an invite)"
}

usage() {
	cat <<'USAGE'
reFLOP installer: downloads a release, verifies its signature and SHA-256, and
installs it.

  Guest machine (macOS or Linux), the reflop client:
    curl -fsSL https://reflop.ai/install.sh | sh
  Owner machine (Linux, the one with the GPU), reflopd:
    curl -fsSL https://reflop.ai/install.sh | sh -s -- --server

Options:
  --server            install reflopd instead of the client
  --client            install the client (default)
  --version vX.Y.Z    install a specific release (default: latest), or a
                      pre-release such as v0.9.0-rc1
  -h, --help          show this help

Environment:
  REFLOP_VERSION      same as --version
  REFLOP_INSTALL_DIR  where reflopd (or the reflop command) goes (default: ~/.local/bin)
  REFLOP_PYTHON       Python for the client: a venv's Python gets the client
                      installed into that venv; any other Python makes the
                      private venv ~/.local/share/reflop/client-venv
                      (default: the active venv, else a uv tool, else python3)

The client is also on PyPI: `uv add reflop` or `pip install reflop`.
USAGE
}

pick_python() {
	if [ -n "${REFLOP_PYTHON:-}" ]; then
		py=$REFLOP_PYTHON
	elif [ -n "${VIRTUAL_ENV:-}" ] && [ -x "${VIRTUAL_ENV}/bin/python" ]; then
		py="${VIRTUAL_ENV}/bin/python"
	elif has python3; then
		py=python3
	else
		py=""
	fi
}

# Where the client goes (after pick_python): "venv" (into $py's venv:
# REFLOP_PYTHON when it is a venv's Python, else the active venv), "uv-tool",
# or "private" (a venv of its own made with $py). An explicit REFLOP_PYTHON
# that is not a venv's never becomes a uv tool.
client_target() {
	if [ -n "${REFLOP_PYTHON:-}" ]; then
		if "$py" -c 'import sys; sys.exit(0 if sys.prefix != sys.base_prefix else 1)' 2>/dev/null; then
			echo venv
		else
			echo private
		fi
	elif [ -n "${VIRTUAL_ENV:-}" ] && [ -n "$py" ]; then
		echo venv
	elif has uv; then
		echo uv-tool
	else
		echo private
	fi
}

# The version in the Python file names. The build normalizes it (PEP 440),
# which for a release tag only drops the pre-release's hyphen: 0.9.0-rc1
# ships as reflop-0.9.0rc1-py3-none-any.whl.
python_version() { printf '%s\n' "$1" | sed 's/-//'; }

install_client() {
	pyversion=$(python_version "$version")
	wheel="reflop-${pyversion}-py3-none-any.whl"
	say "installing the reflop client ${tag}"
	download "${BASE_URL}/download/${tag}/${wheel}" "$tmp/$wheel" || die "download failed: ${wheel}"
	verify "$tmp/$wheel" "$wheel" "$tmp/checksums.txt"
	say "checksum verified"
	pick_python
	target=$(client_target)
	if [ "$target" = venv ]; then
		# Inside a project venv: install the library where your code imports it.
		if has uv; then
			uv pip install --python "$py" "$tmp/$wheel"
		else
			"$py" -m pip install "$tmp/$wheel"
		fi
		say "installed reflop into $("$py" -c 'import sys; print(sys.prefix)')"
	elif [ "$target" = uv-tool ]; then
		uv tool install --force "$tmp/$wheel"
		say "installed the reflop command with uv (its own environment)"
	else
		[ -n "$py" ] || die "Python 3.10+ is required (or install uv: https://docs.astral.sh/uv/)"
		"$py" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || die "Python 3.10+ is required"
		venv="${HOME}/.local/share/reflop/client-venv"
		say "creating ${venv}"
		"$py" -m venv "$venv"
		"$venv/bin/python" -m pip install -q --upgrade pip
		"$venv/bin/python" -m pip install "$tmp/$wheel"
		target_dir
		mkdir -p "$dir"
		ln -sf "$venv/bin/reflop" "$dir/reflop"
		say "installed ${dir}/reflop"
		path_hint "$dir"
	fi
	say "to use reflop from your own training code, add it to that project's environment:"
	say "  uv add reflop==${pyversion}        # or: pip install reflop==${pyversion}"
	say "next: reflop pair <invite-code>   (ask the GPU Owner for a code from: reflopd invite --name <you>)"
}

main() {
	mode=client
	tag=${REFLOP_VERSION:-}
	while [ $# -gt 0 ]; do
		case "$1" in
			--server) mode=server ;;
			--client) mode=client ;;
			--version) shift; tag=${1:-} ;;
			--version=*) tag=${1#--version=} ;;
			-h | --help) usage; exit 0 ;;
			*) die "unknown option: $1" ;;
		esac
		shift
	done
	detect_platform
	[ -n "$tag" ] || tag=$(latest_tag)
	case "$tag" in v*) ;; *) tag="v${tag}" ;; esac
	printf '%s\n' "$tag" | grep -Eqx "$TAG_RE" ||
		die "not a reflop release tag: ${tag} (expected vX.Y.Z, or a pre-release such as v0.9.0-rc1)"
	version=${tag#v}
	tmp=$(mktemp -d 2>/dev/null || mktemp -d -t reflop)
	trap 'rm -rf "$tmp"' EXIT
	trap 'exit 130' INT TERM
	download "${BASE_URL}/download/${tag}/checksums.txt" "$tmp/checksums.txt" || die "download failed: checksums.txt for ${tag}"
	download "${BASE_URL}/download/${tag}/checksums.txt.sig" "$tmp/checksums.txt.sig" ||
		die "download failed: checksums.txt.sig for ${tag} (releases before v0.1.6 are unsigned)"
	verify_signature "$tmp/checksums.txt" "$tmp/checksums.txt.sig"
	say "release signature verified"
	if [ "$mode" = server ]; then
		install_server
	else
		install_client
	fi
}

# REFLOP_INSTALL_TEST=1 only defines the functions (tests/client/test_install_script.py).
[ "${REFLOP_INSTALL_TEST:-}" = 1 ] || main "$@"
