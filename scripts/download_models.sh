#!/bin/sh
# Fetch the four TSAC model files. See THIRD_PARTY.md for the digest source.
set -eu

case ${1-} in
    -h|--help) echo "Usage: $0 [output_dir]"; exit 0 ;;
    '') [ "$#" -eq 0 ] || { echo "Empty output directory" >&2; exit 2; } ;;
esac
[ "$#" -le 1 ] || { echo "Usage: $0 [output_dir]" >&2; exit 2; }

script_dir=$(CDPATH= cd -P "$(dirname "$0")" && pwd)
manifest=$script_dir/models.sha256
gh=https://github.com/Hope2333/tsac-ng/releases/download/v0.1.0-models
hf=https://huggingface.co/Hope2333/tsac-ng-models/resolve/main

if command -v sha256sum >/dev/null 2>&1; then
    digest() { sha256sum < "$1"; }
elif command -v shasum >/dev/null 2>&1; then
    digest() { shasum -a 256 < "$1"; }
else
    echo 'Need sha256sum or shasum to verify downloads.' >&2
    exit 1
fi
if command -v curl >/dev/null 2>&1; then
    fetch() { curl -q -fsSL --proto '=https' --proto-redir '=https' -o "$1" "$2"; }
elif command -v wget >/dev/null 2>&1; then
    fetch() { wget -nv -O "$1" "$2"; }
else
    echo 'Need curl or wget to download models.' >&2
    exit 1
fi

dir=${1-/usr/share/tsac}
case $dir in -*) dir=./$dir ;; esac
if [ "$#" -eq 0 ] && { ! mkdir -p "$dir" 2>/dev/null || [ ! -w "$dir" ]; }; then
    dir=./models/tsac
    echo "System model directory unavailable; using $dir" >&2
fi
mkdir -p "$dir"

tmp=
cleanup() {
    if [ -n "$tmp" ]; then rm -f "$tmp"; tmp=; fi
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

verified() {
    [ -f "$1" ] && [ -s "$1" ] || return 1
    actual=$(digest "$1") || return 1
    [ "${actual%% *}" = "$2" ]
}

install_model() {
    dest=$dir/$name
    if verified "$dest" "$expected"; then
        echo "[skip] $name (verified)"
        return 0
    fi
    if [ -d "$dest" ]; then
        echo "[FAIL] $dest is a directory" >&2
        return 1
    fi
    for url in "$gh/$name" "$hf/$name?download=true"; do
        tmp=$(mktemp "$dir/.$name.XXXXXX") || return 1
        echo "Fetching $url"
        if ! fetch "$tmp" "$url" </dev/null; then
            echo "Download failed: $url" >&2
        elif ! verified "$tmp" "$expected"; then
            echo "SHA-256 mismatch: $url" >&2
        else
            chmod 644 "$tmp" && mv -f "$tmp" "$dest" || return 1
            tmp=
            echo "[ok] $name (verified)"
            return 0
        fi
        cleanup
    done
    echo "[FAIL] No verified download for $name; existing files unchanged." >&2
    return 1
}

failed=0
for name in dac_mono_q8.bin dac_stereo_q8.bin tsac_mono_q8.bin tsac_stereo_q8.bin; do
    expected=$(awk -v model="$name" '$2 == model { print $1 }' "$manifest")
    if [ "${#expected}" -ne 64 ]; then
        echo "Missing or invalid SHA-256 for $name in $manifest" >&2
        exit 1
    fi
    install_model || { cleanup; failed=1; }
done
[ "$failed" -eq 0 ] || exit 1
echo "Verified all four models in $dir"
