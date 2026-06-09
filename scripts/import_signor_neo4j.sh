#!/usr/bin/env bash
set -euo pipefail

# Import processed SIGNOR CSVs into an existing Neo4j Community installation.
# Required:
#   NEO4J_PASSWORD=...
#
# Optional:
#   NEO4J_HOME=/path/to/neo4j
#   NEO4J_IMPORT_DIR=/path/to/neo4j/import
#   CYPHER_SHELL=/path/to/cypher-shell
#   NEO4J_URL=bolt://localhost:7687
#   NEO4J_USER=neo4j
#   DRY_RUN=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ "${LOAD_DOTENV:-1}" == "1" && -f "${REPO_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"
  set +a
fi

NEO4J_USER="${NEO4J_USER:-neo4j}"
NEO4J_URL="${NEO4J_URL:-bolt://localhost:7687}"
NODES_SRC="${NODES_SRC:-${REPO_ROOT}/data/signor/processed/nodes.csv}"
EDGES_SRC="${EDGES_SRC:-${REPO_ROOT}/data/signor/processed/edges.csv}"
NODES_IMPORT_NAME="${NODES_IMPORT_NAME:-signor_nodes.csv}"
EDGES_IMPORT_NAME="${EDGES_IMPORT_NAME:-signor_edges.csv}"
DRY_RUN="${DRY_RUN:-0}"

if [[ -z "${NEO4J_PASSWORD:-}" ]]; then
  echo "NEO4J_PASSWORD is required." >&2
  exit 1
fi

if [[ ! -f "${NODES_SRC}" ]]; then
  echo "Missing SIGNOR nodes CSV: ${NODES_SRC}" >&2
  echo "Run scripts/prepare_signor_kg.py first." >&2
  exit 1
fi

if [[ ! -f "${EDGES_SRC}" ]]; then
  echo "Missing SIGNOR edges CSV: ${EDGES_SRC}" >&2
  echo "Run scripts/prepare_signor_kg.py first." >&2
  exit 1
fi

if [[ -z "${NEO4J_IMPORT_DIR:-}" ]]; then
  if [[ -n "${NEO4J_HOME:-}" ]]; then
    NEO4J_IMPORT_DIR="${NEO4J_HOME}/import"
  else
    cat >&2 <<'EOF'
Set NEO4J_IMPORT_DIR or NEO4J_HOME.

Examples:
  NEO4J_HOME=/path/to/neo4j NEO4J_PASSWORD=... scripts/import_signor_neo4j.sh
  NEO4J_IMPORT_DIR=/var/lib/neo4j/import NEO4J_PASSWORD=... scripts/import_signor_neo4j.sh
EOF
    exit 1
  fi
fi

echo "Neo4j URL: ${NEO4J_URL}"
echo "Neo4j user: ${NEO4J_USER}"
echo "Neo4j import dir: ${NEO4J_IMPORT_DIR}"
echo "Nodes source: ${NODES_SRC}"
echo "Edges source: ${EDGES_SRC}"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "DRY_RUN=1, not copying or importing."
  exit 0
fi

if [[ -z "${CYPHER_SHELL:-}" ]]; then
  if command -v cypher-shell >/dev/null 2>&1; then
    CYPHER_SHELL="$(command -v cypher-shell)"
  elif [[ -n "${NEO4J_HOME:-}" && -x "${NEO4J_HOME}/bin/cypher-shell" ]]; then
    CYPHER_SHELL="${NEO4J_HOME}/bin/cypher-shell"
  else
    echo "Could not find cypher-shell. Set CYPHER_SHELL or NEO4J_HOME." >&2
    exit 1
  fi
fi

echo "cypher-shell: ${CYPHER_SHELL}"

mkdir -p "${NEO4J_IMPORT_DIR}"
cp "${NODES_SRC}" "${NEO4J_IMPORT_DIR}/${NODES_IMPORT_NAME}"
cp "${EDGES_SRC}" "${NEO4J_IMPORT_DIR}/${EDGES_IMPORT_NAME}"

"${CYPHER_SHELL}" -a "${NEO4J_URL}" -u "${NEO4J_USER}" -p "${NEO4J_PASSWORD}" <<CYPHER
CREATE CONSTRAINT protein_id IF NOT EXISTS
FOR (p:protein) REQUIRE p.id IS UNIQUE;

CREATE INDEX protein_name IF NOT EXISTS
FOR (p:protein) ON (p.name);

LOAD CSV WITH HEADERS FROM 'file:///${NODES_IMPORT_NAME}' AS row
WITH row
WHERE row.\`:LABEL\` = 'protein'
MERGE (p:protein {id: row.\`identifier:ID\`})
SET p.name = row.name,
    p.database = row.database;

LOAD CSV WITH HEADERS FROM 'file:///${EDGES_IMPORT_NAME}' AS row
WITH row
WHERE row.\`:TYPE\` = 'UPREGULATE'
MATCH (source:protein {id: row.\`:START_ID\`})
MATCH (target:protein {id: row.\`:END_ID\`})
MERGE (source)-[rel:UPREGULATE]->(target)
SET rel.score = coalesce(toFloat(row.\`score:float\`), 1.0),
    rel.effect = row.\`effect:string[]\`,
    rel.mechanism = row.\`mechanism:string[]\`,
    rel.pmid = row.\`pmid:string[]\`,
    rel.signor_id = row.\`signor_id:string[]\`;

LOAD CSV WITH HEADERS FROM 'file:///${EDGES_IMPORT_NAME}' AS row
WITH row
WHERE row.\`:TYPE\` = 'DOWNREGULATE'
MATCH (source:protein {id: row.\`:START_ID\`})
MATCH (target:protein {id: row.\`:END_ID\`})
MERGE (source)-[rel:DOWNREGULATE]->(target)
SET rel.score = coalesce(toFloat(row.\`score:float\`), 1.0),
    rel.effect = row.\`effect:string[]\`,
    rel.mechanism = row.\`mechanism:string[]\`,
    rel.pmid = row.\`pmid:string[]\`,
    rel.signor_id = row.\`signor_id:string[]\`;

MATCH (p:protein)
RETURN count(p) AS proteins;

MATCH ()-[r:UPREGULATE|DOWNREGULATE]->()
RETURN type(r) AS type, count(r) AS edges
ORDER BY type;
CYPHER
