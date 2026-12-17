#!/usr/bin/env bash
set -euo pipefail
package=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project=$(pwd -P)
root=$(git rev-parse --show-toplevel)
if [[ "$(basename "$project")" != 01-lru-cache || ! -f include/LRUCache.hpp || ! -f include/AdaptiveLRUV6.hpp || ! -f include/FullyRecycledLRUCache.hpp ]]; then
    echo 'Run from the existing 01-lru-cache directory with V0–V6 installed.' >&2
    exit 1
fi
backup=$(mktemp -d /tmp/lru-finalize-backup.XXXXXX)
install_file() {
    local source=$1 destination=$2 backup_name=$3
    if [[ -f "$destination" ]] && cmp -s "$source" "$destination"; then
        echo "Unchanged: $destination"
        return
    fi
    if [[ -e "$destination" ]]; then
        cp -p "$destination" "$backup/$backup_name"
    fi
    mkdir -p "$(dirname "$destination")"
    cp "$source" "$destination"
    echo "Installed: $destination"
}
install_file "$package/project/README.md" "$project/README.md" README.md
install_file "$package/project/REFLECTION.md" "$project/REFLECTION.md" REFLECTION.md
install_file "$package/project/CMakeLists.txt" "$project/CMakeLists.txt" CMakeLists.txt
install_file "$package/github/lru-cache-ci.yml" "$root/.github/workflows/lru-cache-ci.yml" lru-cache-ci.yml
printf '\nPrevious versions (if present) saved to: %s\n' "$backup"
echo 'No implementation, test, or benchmark source has been modified. No git commit was made.'
