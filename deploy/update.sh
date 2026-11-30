#!/usr/bin/env bash
# Updates the running app to one commit. The GitHub Actions deploy job runs this
# on the server as the ubuntu user (see DEPLOYMENT_AWS.md, "Automatic deployment").
# Its output appears in the GitHub Actions log, so do not print app logs or
# settings here: they can contain user questions or secrets.
set -euo pipefail

commit="${1:?Usage: update.sh <commit-sha>}"
export GIT_TERMINAL_PROMPT=0

cd /home/ubuntu/rag-learning

branch="$(git rev-parse --abbrev-ref HEAD)"
if [ "$branch" != "main" ]; then
    echo "The server is on branch '$branch', not 'main'. Nothing was changed." >&2
    exit 1
fi

git fetch --quiet origin main
# Fails instead of overwriting anything if the server copy has its own commits.
git merge --ff-only "$commit"

# CPU-only torch first, so pip never downloads the much larger GPU build.
torch_version="$(sed -n 's/^torch==//p' requirements.txt | tr -d '\r')"
.venv/bin/pip install --quiet "torch==$torch_version" \
    --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install --quiet -r requirements.txt

sudo cp -r frontend/. /var/www/rag/
sudo sed -i 's|^const API_BASE_URL = .*|const API_BASE_URL = "/api";|' /var/www/rag/js/app.js
grep -q '^const API_BASE_URL = "/api";' /var/www/rag/js/app.js

sudo systemctl restart rag

for _ in $(seq 1 36); do
    if curl -fsS --max-time 10 http://127.0.0.1:8000/health/ready 2>/dev/null; then
        echo
        echo "Server is ready at commit $(git rev-parse --short HEAD)."
        exit 0
    fi
    sleep 5
done

echo "The app did not become ready. On the server, run:" >&2
echo "  sudo journalctl -u rag -n 80 --no-pager" >&2
exit 1
