#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
mkdir -p backups
file="backups/restock-$(date -u +%Y%m%d-%H%M%S).dump"
tmp="${file}.partial"
trap 'rm -f "$tmp"' EXIT
docker compose --env-file .env.infrastructure -f compose.production.yml exec -T postgres pg_dump -Fc -U restock_admin restock > "$tmp"
test -s "$tmp"
mv "$tmp" "$file"
echo "Backup created at $file. Copy encrypted backup off-host and test restore."
