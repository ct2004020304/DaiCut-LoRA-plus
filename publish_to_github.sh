#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: ./publish_to_github.sh https://github.com/USERNAME/DaiCut-LoRA-plus.git"
  exit 1
fi

REPO_URL="$1"

if [[ ! -d .git ]]; then
  git init -b main
fi

git add .
if ! git diff --cached --quiet; then
  git commit -m "Initial release of DaiCut-LoRA++ research code"
fi

if git remote get-url origin >/dev/null 2>&1; then
  git remote set-url origin "$REPO_URL"
else
  git remote add origin "$REPO_URL"
fi

git remote -v
git push -u origin main
