#!/bin/sh
set -eu
cd "$(dirname "$0")/personal-rag"
docker info >/dev/null 2>&1 || { echo "Install and start Docker Desktop or Docker Engine first."; exit 1; }
docker compose -f compose.local.yml up --build --wait
echo "DocMind is ready at http://127.0.0.1:8501"
if command -v open >/dev/null 2>&1; then open http://127.0.0.1:8501 || true
elif command -v xdg-open >/dev/null 2>&1; then xdg-open http://127.0.0.1:8501 || true
fi
echo "For local AI chat, download llama3 (several GB). Search works without it."
printf "Download now? [y/N] "
read -r choice || choice=n
case "$choice" in
  y|Y) docker compose -f compose.local.yml exec -T ollama ollama pull llama3 ;;
esac
