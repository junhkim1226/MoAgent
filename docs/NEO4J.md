# Neo4j Knowledge Graph

MoAgent can use Neo4j as an optional knowledge-graph evidence source during
in-silico verification and target expansion. If Neo4j is not available, run with
`NO_KG=1` or pass `--no-kg`.

The graph currently uses processed SIGNOR interactions. MoAgent only requires a
single local Neo4j Community database, Bolt access, and Cypher `LOAD CSV`.

## Runtime Variables

Use environment variables or `.env`:

```bash
NEO4J_URL=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=
NEO4J_HOME=/path/to/neo4j
NEO4J_IMPORT_DIR=/path/to/neo4j/import
```

`NEO4J_HOME` is optional when `neo4j` and `cypher-shell` are already on `PATH`.
`NEO4J_IMPORT_DIR` defaults to `$NEO4J_HOME/import`.

## Install Neo4j Community

Install Neo4j Community Edition using the package or tarball workflow preferred
for your machine. For a tarball install, keep Neo4j under an ignored local path
such as:

```text
external/neo4j/current
external/neo4j/java/jdk-21
```

Use a Java version supported by your Neo4j Community release. Example shell
setup for a local Java 21 install:

```bash
export JAVA_HOME="$PWD/external/neo4j/java/jdk-21"
export NEO4J_HOME="$PWD/external/neo4j/current"
export PATH="$JAVA_HOME/bin:$PATH"
```

Set the initial password before first startup:

```bash
"$NEO4J_HOME/bin/neo4j-admin" dbms set-initial-password "$NEO4J_PASSWORD"
```

Recommended local configuration in `$NEO4J_HOME/conf/neo4j.conf`:

```text
server.default_listen_address=127.0.0.1
server.bolt.listen_address=127.0.0.1:7687
server.http.listen_address=127.0.0.1:7474
server.memory.heap.initial_size=512m
server.memory.heap.max_size=2g
server.memory.pagecache.size=512m
dbms.usage_report.enabled=false
```

Start and check the server:

```bash
"$NEO4J_HOME/bin/neo4j" start
"$NEO4J_HOME/bin/cypher-shell" \
  -a "$NEO4J_URL" \
  -u "$NEO4J_USER" \
  -p "$NEO4J_PASSWORD" \
  "RETURN 1 AS ok;"
```

## Expected Graph Schema

`src/moagent/kg_toolkit.py` expects:

- node label: `protein`
- node properties: `id`, `name`, `database`
- protein `name`: HGNC-style gene symbols such as `EGFR`, `MYC`
- relationship types: `UPREGULATE`, `DOWNREGULATE`
- relationship direction: upstream regulator or candidate target to downstream
  TF/effect node
- relationship properties:
  - `score`: numeric confidence or edge weight; higher is stronger
  - `mechanism`: optional text used in detailed path output

The core query searches directed paths:

```cypher
(target:protein)-[:DOWNREGULATE|UPREGULATE*1..5]->(tf:protein)
```

## Prepare SIGNOR CSVs

Download the SIGNOR interaction TSV and place it at:

```text
data/signor/raw/all_data_31_07_25.tsv
```

Convert it to Neo4j-friendly CSVs:

```bash
python scripts/prepare_signor_kg.py \
  --raw data/signor/raw/all_data_31_07_25.tsv \
  --out-dir data/signor/processed
```

Expected outputs:

```text
data/signor/processed/nodes.csv
data/signor/processed/edges.csv
```

The transformation:

- drops rows with missing `SCORE`
- builds nodes from `ENTITYA/IDA` and `ENTITYB/IDB`
- keeps human rows with `TAX_ID == 9606`
- maps SIGNOR effects to `UPREGULATE`, `DOWNREGULATE`, `FORMCOMPLEX`, or
  `UNKNOWN`
- aggregates repeated edges while preserving evidence fields such as PMID,
  mechanism, sentence, and SIGNOR ID

MoAgent imports only protein nodes and `UPREGULATE` / `DOWNREGULATE`
relationships for KG path evidence.

## Import SIGNOR Into Neo4j

With Neo4j running:

```bash
scripts/import_signor_neo4j.sh
```

The script copies:

```text
data/signor/processed/nodes.csv -> $NEO4J_IMPORT_DIR/signor_nodes.csv
data/signor/processed/edges.csv -> $NEO4J_IMPORT_DIR/signor_edges.csv
```

Then it creates:

- `(:protein {id, name, database})`
- `(:protein)-[:UPREGULATE]->(:protein)`
- `(:protein)-[:DOWNREGULATE]->(:protein)`

Dry-run resolved paths first:

```bash
DRY_RUN=1 scripts/import_signor_neo4j.sh
```

## Inspect The Loaded Graph

```bash
cypher-shell -a "$NEO4J_URL" -u "$NEO4J_USER" -p "$NEO4J_PASSWORD" <<'CYPHER'
MATCH (p:protein)
RETURN count(p) AS proteins;

MATCH ()-[r:UPREGULATE|DOWNREGULATE]->()
RETURN type(r) AS type, count(r) AS edges
ORDER BY type;
CYPHER
```

For the SIGNOR file used during development, expected imported counts were:

```text
proteins: 7757
DOWNREGULATE edges: 4970
UPREGULATE edges: 9046
```

Counts may change if you use a newer SIGNOR download.

## Python Smoke Test

```bash
python - <<'PY'
import os
from moagent.kg_toolkit import KGToolkit

kg = KGToolkit(
    base_dir=".",
    neo4j_url=os.environ["NEO4J_URL"],
    neo4j_user=os.environ["NEO4J_USER"],
    neo4j_password=os.environ["NEO4J_PASSWORD"],
)

print(
    kg.get_all_shortest_paths_between_target_tf_abstract(
        ["EGFR"],
        ["STAT3"],
        max_path_length=2,
    )
)
PY
```

You should see a successful Neo4j connection and non-empty path coverage for the
SIGNOR graph.

## Run MoAgent With KG Evidence

After preprocessing LINCS metadata:

```bash
CELL=A549 scripts/process_data.sh
```

Run a KG-enabled precompute test while keeping DTI disabled:

```bash
NO_DTI=1 RUN_MODE=precompute scripts/run_lincs_query.sh
```

Disable KG explicitly:

```bash
NO_KG=1 RUN_MODE=precompute scripts/run_lincs_query.sh
```

## Troubleshooting

- `Could not connect to Neo4j database`: check port `7687`, credentials, and
  whether the server is running.
- `cypher-shell` not found: set `NEO4J_HOME` or `CYPHER_SHELL`.
- `LOAD CSV` cannot find the file: set `NEO4J_IMPORT_DIR` to the active database
  import directory and rerun `scripts/import_signor_neo4j.sh`.
- Empty KG evidence: verify exact gene symbols and directed
  `UPREGULATE`/`DOWNREGULATE` paths from candidate targets to TFs.
- `score` errors or odd ranking: ensure `score` is numeric. Missing scores are
  imported as `1.0`.

## References

- Neo4j Cypher `LOAD CSV` manual:
  https://neo4j.com/docs/cypher-manual/current/clauses/load-csv/
- SIGNOR:
  https://signor.uniroma2.it/
