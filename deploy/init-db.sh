#!/bin/sh
set -eu
# Docker's initialization runs once, only when the PostgreSQL data volume is empty.
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" --set=app_password="$RESTOCK_DB_PASSWORD" <<'SQL'
CREATE ROLE restock LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION PASSWORD :'app_password';
GRANT CONNECT ON DATABASE restock TO restock;
GRANT USAGE,CREATE ON SCHEMA public TO restock;
SQL
