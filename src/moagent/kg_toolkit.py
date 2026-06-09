
import os
import json
from typing import Dict, List, Any, Optional
from py2neo import Graph
import pandas as pd
from collections import defaultdict

class KGToolkit:
    """A toolkit for interacting with the knowledge graph."""

    def __init__(self, base_dir: str, neo4j_url: str, neo4j_user: str, neo4j_password: str):
        """Initializes the KGToolkit.

        Args:
            base_dir (str): The base directory containing the data files.
            neo4j_url (str): The URL for the Neo4j database.
            neo4j_user (str): The username for the Neo4j database.
            neo4j_password (str): The password for the Neo4j database.
        """
        self.base_dir = base_dir
        self.graph = self._connect_to_neo4j(neo4j_url, neo4j_user, neo4j_password)

    def _connect_to_neo4j(self, url, user, password):
        """Establishes a connection to the Neo4j database."""
        try:
            graph = Graph(url, auth=(user, password))
            # Check the connection
            graph.run("RETURN 1")
            print("Successfully connected to Neo4j database.")
            return graph
        except Exception as e:
            print(f"ERROR: Could not connect to Neo4j database. Please check your credentials and connection details. Error: {e}")
            return None
        
    def get_all_shortest_paths_between_target_tf_abstract(self, target_gene_list: list, tf_gene_list: list, max_path_length: int = 5) -> Optional[List[str]]:
        """
        Retrieves all shortest paths between two gene list in the Neo4j KG.
        Returns:
            A list of gene symbols representing the shortest path, or None if no path exists.
        """
        if not self.graph:
            print("ERROR: No connection to Neo4j database.")
            return None

        print(f"--- Retrieving shortest path : {target_gene_list} -> {tf_gene_list} ---")
        
        _target_gene_list = []
        for gene in target_gene_list:
            if gene not in tf_gene_list:
                _target_gene_list.append(gene)
        
        query_1 = """
        // 1. Collect all target and TF nodes.
        UNWIND $targetList AS targetName
        MATCH (target:protein {name: targetName})
        WITH collect(target) AS targets
        
        UNWIND $tfList AS tfName
        MATCH (tf:protein {name: tfName})
        WITH targets, collect(tf) AS tfNodes
        
        // 2. Enumerate all target-TF pairs and keep rows even when no path exists.
        UNWIND targets AS target
        UNWIND tfNodes AS tf
        """
        query_2 = f"""
        OPTIONAL MATCH path = allShortestPaths((target)-[:DOWNREGULATE|UPREGULATE*1..{max_path_length}]->(tf))

        // 3. Aggregate by target.
        WITH target,
            // Collect only TF names without paths.
            collect(CASE WHEN path IS NULL THEN tf.name ELSE null END) AS uncovered_tfs,
            
            // Count only TFs with paths.
            count(DISTINCT CASE WHEN path IS NOT NULL THEN tf ELSE null END) AS total_tf_coverage,
            
            // Average path distance and path length only for existing paths.
            avg(CASE WHEN path IS NOT NULL THEN reduce(totalDistance = 0.0, r IN relationships(path) | totalDistance + (1 - r.score)) ELSE null END) AS avg_distance,
            avg(length(path)) AS avg_path_length

        // 4. Return final aggregate results.
        RETURN
            target.name AS Target,
            total_tf_coverage,    
            coalesce(avg_distance, 0.0) AS avg_distance,
            coalesce(avg_path_length, 0.0) AS avg_path_length,
            [name IN uncovered_tfs WHERE name IS NOT NULL] AS uncovered_tf_names
        ORDER BY
            total_tf_coverage DESC, avg_distance ASC
        """
        
        query = query_1 + query_2
        
        try:
            query_results = self.graph.run(query, targetList=_target_gene_list, tfList=tf_gene_list).data()
            for record in query_results:
                target = record["Target"]
                total_tf_coverage = record["total_tf_coverage"]
                avg_distance = record["avg_distance"]
                avg_path_length = record["avg_path_length"]
                # print(f"Target: {target}, Total TF Coverage: {total_tf_coverage}, Average Distance: {avg_distance:.2f}, Average Path Length: {avg_path_length:.2f}")

            return query_results
        except Exception as e:
            print(f"An error occurred during path retrieval: {e}")
            raise ValueError("An error occurred while retrieving the shortest paths. Please check your query and data.")
        
    def get_all_shortest_paths_between_target_tf_details(self, target_gene_list: list, tf_gene_list: list, max_path_length: int = 5) -> Optional[List[str]]:
        if not self.graph:
            print("ERROR: No connection to Neo4j database.")
            return None

        print(f"--- Retrieving shortest path : {target_gene_list} -> {tf_gene_list} ---")
        
        _target_gene_list = []
        for gene in target_gene_list:
            if gene not in tf_gene_list:
                _target_gene_list.append(gene)
        
        query_1 = """
        // 1. Enumerate all target-TF pairs.
        UNWIND $targetList AS targetName
        UNWIND $tfList AS tfName

        // 2. Match protein nodes by name.
        MATCH (target:protein {name: targetName})
        MATCH (tf:protein {name: tfName})
        """

        query_2 = f"""
        // 3. Find all shortest paths from target to TF.
        // allShortestPaths returns each shortest path as a separate row.
        OPTIONAL MATCH path = allShortestPaths((target)-[:DOWNREGULATE|UPREGULATE*1..{max_path_length}]->(tf))
        """

        query_3 = """
        // 4. Compute detailed information and total score for each path.
        WITH target.name AS Target, tf.name AS TF,
            CASE
                WHEN path IS NOT NULL THEN
                    // Sum scores across all relationships in the path.
                    reduce(score_sum = 0.0, r IN relationships(path) | score_sum + r.score)
                ELSE
                    0.0 // no path has score 0
            END AS path_score,
            CASE
                WHEN path IS NOT NULL THEN
                    // Build a list containing node and relationship details.
                    [idx IN range(0, size(nodes(path)) - 2) | {
                        start_node_name: nodes(path)[idx].name,
                        relationship_type: type(relationships(path)[idx]),
                        mechanism: relationships(path)[idx].mechanism,
                        end_node_name: nodes(path)[idx+1].name
                    }]
                ELSE
                    []
            END AS Path_list

        // 5. Sort by computed path_score, highest score first.
        // For multiple paths between the same target-TF pair, stronger paths appear first.
        ORDER BY path_score DESC

        // 6. Return final results.
        RETURN Target, TF, Path_list, path_score
        """
        
        query = query_1 + query_2 + query_3
        
        results = defaultdict(list)

        try:
            query_results = self.graph.run(query, targetList=_target_gene_list, tfList=tf_gene_list).data()
            for record in query_results:
                target = record["Target"]
                tf = record["TF"]
                path = record["Path_list"]
                path_score = record["path_score"]
                # print(f"Target: {target}, TF: {tf}, Path: {path}, Score: {path_score}")

                key = f"{target} -> {tf}"
                
                if len(path) > 0:
                    results[key].append(path)
                else:
                    results[key].append(f"No path found {max_path_length} hops")

            return results
        except Exception as e:
            print(f"An error occurred during path retrieval: {e}")
            raise ValueError("An error occurred while retrieving the shortest paths. Please check your query and data.")

if __name__ == "__main__":
    # Example usage of KGToolkit
    # Replace with your actual Neo4j credentials
    NEO4J_URL = os.environ.get("NEO4J_URL", "bolt://localhost:7687")
    NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
    NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
    BASE_DATA_DIR = "./data"

    # Initialize toolkit
    kg = KGToolkit(
        base_dir=BASE_DATA_DIR,
        neo4j_url=NEO4J_URL,
        neo4j_user=NEO4J_USER,
        neo4j_password=NEO4J_PASSWORD
    )

    if kg.graph:
        # Example gene lists
        targets = ["EGFR", "BRCA1"]
        tfs = ["MYC", "TP53", "JUN"]

        print("\n1. Retrieving abstract shortest paths...")
        abstract_results = kg.get_all_shortest_paths_between_target_tf_abstract(targets, tfs)
        if abstract_results:
            for res in abstract_results:
                print(f"Target: {res['Target']}, Coverage: {res['total_tf_coverage']}, Avg Dist: {res['avg_distance']:.2f}")

        print("\n2. Retrieving detailed shortest paths...")
        detailed_results = kg.get_all_shortest_paths_between_target_tf_details(targets, tfs)
        if detailed_results:
            for key, paths in detailed_results.items():
                print(f"\nPath: {key}")
                for i, path in enumerate(paths):
                    if isinstance(path, list):
                        print(f"  Option {i+1}: {' -> '.join([p['start_node_name'] for p in path] + [path[-1]['end_node_name']])}")
                    else:
                        print(f"  {path}")
    else:
        print("\nSkipping examples due to connection failure.")
