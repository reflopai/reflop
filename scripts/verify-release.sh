#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Rebuild a reFLOP release from its tag and check that the release's assets
# are exactly what the tag builds.
#
#   scripts/verify-release.sh vX.Y.Z ASSETS_DIR [REBUILT_DIR]
#
# ASSETS_DIR holds the release's assets (gh release download). The script
# clones this repository at the tag and repeats the build of
# .goreleaser.yaml: its hooks (the Python client built with the tools pinned
# in scripts/release-build-requirements.txt) and its go build of reflopd for
# linux/amd64 and linux/arm64, with the same flags and the go.mod toolchain.
# Then it checks that:
#   - checksums.txt lists exactly the two reflopd archives, the rebuilt
#     Python files and install.sh, and every asset matches it;
#   - the wheel and the sdist are the rebuilt files byte for byte, and
#     install.sh is the tag's (releases before 0.9.6 have none);
#   - each reflopd archive is, byte for byte, the archive .goreleaser.yaml
#     makes of the rebuilt binary and the tag's LICENSE, NOTICE, README.md
#     and CHANGELOG.md. The archives are read and written with the code
#     `reflopd update` reads them with (selfupdate.ReadArchive and
#     WriteArchive), built from this checkout (ADR-180).
# scripts/sign-release.sh runs it before signing, so a release built by a
# compromised CI or build tool is never signed.
#
# REBUILT_DIR skips the rebuild and compares against a directory laid out as
# the rebuild leaves it: bin/reflopd_linux_{amd64,arm64}, python/ (the wheel
# and the sdist), tag/ (LICENSE, NOTICE, README.md, CHANGELOG.md), install.sh
# and date (the tag commit's date, as GoReleaser's CommitDate).
set -eu
export LC_ALL=C

tag=${1:?usage: scripts/verify-release.sh vX.Y.Z ASSETS_DIR [REBUILT_DIR]}
assets=${2:?usage: scripts/verify-release.sh vX.Y.Z ASSETS_DIR [REBUILT_DIR]}
v=${tag#v}
root=$(cd "$(dirname "$0")/.." && pwd)
archs="amd64 arm64"
docs="CHANGELOG.md LICENSE NOTICE README.md"

die() { printf 'verify-release: %s\n' "$*" >&2; exit 1; }
[ -f "$assets/checksums.txt" ] || die "no checksums.txt in $assets"

tmp=$(mktemp -d)
trap 'chmod -R u+w "$tmp" 2>/dev/null; rm -rf "$tmp"' EXIT

# Go reads its settings from the environment and from `go env -w`; ignore
# both, as a fresh CI runner has neither. gorun DIR cmd... runs in the
# module at DIR with its go.mod toolchain.
gorun() {
	tc=$(sed -n 's/^toolchain //p' "$1/go.mod")
	[ -n "$tc" ] || tc=go$(sed -n 's/^go //p' "$1/go.mod")
	(cd "$1" && shift && env -u GOFLAGS -u GOEXPERIMENT -u GOPROXY -u GOSUMDB -u GONOSUMDB -u GOPRIVATE \
		-u GONOPROXY -u GOINSECURE -u GOAMD64 -u GOARM64 -u GOOS -u GOARCH GOENV=off GOTOOLCHAIN="$tc" "$@")
}

rebuild() {
	out=$1
	commit=$(git -C "$root" rev-parse --verify -q "$tag^{commit}") || die "no tag $tag in $root"
	src=$tmp/src
	git clone -q "$root" "$src"
	git -C "$src" -c advice.detachedHead=false checkout -q "$commit"
	mkdir -p "$out/bin" "$out/python" "$out/tag"
	for f in $docs; do cp "$src/$f" "$out/tag/"; done
	if grep -q 'glob: ./install.sh$' "$src/.goreleaser.yaml"; then cp "$src/install.sh" "$out/"; fi

	# The hooks of .goreleaser.yaml, in order. They also leave dist-python/
	# untracked in the checkout, which go build records as vcs.modified=true
	# in CI too.
	gorun "$src" go mod download
	sed "s/^__version__ = .*/__version__ = \"$v\"/" "$src/client/python/reflop/__init__.py" > "$tmp/init.py"
	cat "$tmp/init.py" > "$src/client/python/reflop/__init__.py"
	reqs=$src/scripts/release-build-requirements.txt
	[ -f "$reqs" ] || reqs=$root/scripts/release-build-requirements.txt # tags before the file existed
	uv venv -q --python 3.12 "$tmp/venv"
	uv pip install -q --python "$tmp/venv/bin/python" --require-hashes --no-deps -r "$reqs"
	(cd "$src" && env -u SOURCE_DATE_EPOCH "$tmp/venv/bin/python" -m build -q --no-isolation \
		--outdir dist-python client/python >/dev/null)
	cp "$src"/dist-python/reflop-* "$out/python/"

	# The builds section of .goreleaser.yaml. GoReleaser's CommitDate is the
	# committer date in UTC.
	date=$(TZ=UTC git -C "$src" log -1 --format=%cd --date=format-local:%Y-%m-%dT%H:%M:%SZ "$commit")
	echo "$date" > "$out/date"
	pkg=github.com/reflopai/reflop/server/reflopd/internal/buildinfo
	for a in $archs; do
		gorun "$src" CGO_ENABLED=0 GOOS=linux GOARCH="$a" go build -trimpath \
			-ldflags "-s -w -X $pkg.Version=$v -X $pkg.Commit=$commit -X $pkg.Date=$date" \
			-o "$out/bin/reflopd_linux_$a" ./server/reflopd/cmd/reflopd
	done
}

if [ $# -ge 3 ]; then
	rebuilt=$3
else
	rebuilt=$tmp/rebuilt
	rebuild "$rebuilt"
fi
ls "$rebuilt"/python/reflop-* >/dev/null 2>&1 || die "the rebuild made no Python files"

(cd "$assets" && sha256sum --check --strict --quiet checksums.txt) || die "assets do not match checksums.txt"
want=$({
	for a in $archs; do echo "reflopd_${v}_linux_$a.tar.gz"; done
	for p in "$rebuilt"/python/*; do basename "$p"; done
	if [ -e "$rebuilt/install.sh" ]; then echo install.sh; fi
} | sort)
got=$(awk '{print $2}' "$assets/checksums.txt" | sort)
[ "$got" = "$want" ] || die "checksums.txt lists
$got
but a rebuild of $tag makes
$want"

for p in "$rebuilt"/python/*; do
	n=$(basename "$p")
	cmp -s "$p" "$assets/$n" || die "$n is not what $tag builds"
done

if [ -e "$rebuilt/install.sh" ]; then
	cmp -s "$rebuilt/install.sh" "$assets/install.sh" || die "install.sh is not the tag's"
fi

# The archives: first read as `reflopd update` reads them, for a precise
# message, then compared byte for byte with the archive the tag builds.
date=$(cat "$rebuilt/date") || die "the rebuild left no commit date"
gorun "$root" go build -o "$tmp/releasearchive" ./server/reflopd/internal/selfupdate/releasearchive
for a in $archs; do
	t=reflopd_${v}_linux_$a.tar.gz
	x=$tmp/x_$a
	mkdir "$x"
	"$tmp/releasearchive" read "$assets/$t" "$x" || die "$t is not in the layout of a release archive"
	cmp -s "$x/reflopd" "$rebuilt/bin/reflopd_linux_$a" || die "reflopd linux/$a in $t is not what $tag builds"
	for f in $docs; do
		cmp -s "$x/$f" "$rebuilt/tag/$f" || die "$f in $t is not the tag's $f"
	done
	"$tmp/releasearchive" write "$tmp/$t" "$date" "$rebuilt/bin/reflopd_linux_$a" "$rebuilt/tag"
	cmp -s "$tmp/$t" "$assets/$t" || die "$t holds the files $tag builds but is not the archive it builds, byte for byte"
done
printf 'verify-release: every asset of %s is what the tag builds\n' "$tag"
