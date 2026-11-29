#!/usr/bin/env bash
set -euo pipefail

tag=$1
notes=$2
dist=$3
assets=(
  "$dist"/pyoko-{cli,c}-"$tag"-{x86_64-unknown-linux-gnu,aarch64-apple-darwin}.tar.gz
  "$dist"/pyoko-{cli,c}-"$tag"-x86_64-pc-windows-msvc.zip
)
for asset in "${assets[@]}"; do
  if [[ ! -f "$asset" ]]; then
    echo "Missing release asset $asset." >&2
    exit 1
  fi
done

draft=$(gh api --paginate "repos/$GH_REPO/releases?per_page=100" |
  jq -sr --arg tag "$tag" '[.[][] | select(.tag_name == $tag)][0].draft')
if [[ "$draft" == false ]]; then
  echo "Release $tag is already published."
  exit 0
fi
if [[ "$draft" == null ]]; then
  gh release create "$tag" --draft --verify-tag --title "$tag"
fi

gh release upload "$tag" "${assets[@]}" --clobber
gh release edit "$tag" --notes-file "$notes" --draft=false
