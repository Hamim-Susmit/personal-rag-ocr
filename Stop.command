#!/bin/sh
set -eu
cd "$(dirname "$0")/personal-rag"
docker compose -f compose.local.yml down
