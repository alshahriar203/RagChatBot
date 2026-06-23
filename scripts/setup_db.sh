#!/usr/bin/env bash
# One-time database setup for ragbot (native Postgres 16).
# Requires sudo. Safe to re-run: every step is idempotent.
#
# Creates:
#   - the pgvector OS extension (postgresql-16-pgvector)
#   - role  "ragbot"  (password "ragbot")  -> matches RAGBOT_PG_DSN default
#   - database "ragbot" owned by that role
#   - the "vector" extension inside the ragbot database
set -euo pipefail

PG_VERSION="${PG_VERSION:-16}"
DB_NAME="${DB_NAME:-ragbot}"
DB_USER="${DB_USER:-ragbot}"
DB_PASS="${DB_PASS:-ragbot}"

echo ">> Installing pgvector extension package (postgresql-${PG_VERSION}-pgvector) ..."
sudo apt-get install -y "postgresql-${PG_VERSION}-pgvector"

echo ">> Creating role + database + extension ..."
sudo -u postgres psql -v ON_ERROR_STOP=1 <<SQL
DO \$\$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '${DB_USER}') THEN
    CREATE ROLE ${DB_USER} WITH LOGIN PASSWORD '${DB_PASS}';
  END IF;
END
\$\$;

SELECT 'CREATE DATABASE ${DB_NAME} OWNER ${DB_USER}'
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = '${DB_NAME}')\gexec
SQL

sudo -u postgres psql -v ON_ERROR_STOP=1 -d "${DB_NAME}" <<SQL
CREATE EXTENSION IF NOT EXISTS vector;
GRANT ALL ON SCHEMA public TO ${DB_USER};
SQL

echo ">> Done. Verify with:  ragbot init-db"
