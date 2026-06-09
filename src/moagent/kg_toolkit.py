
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
        
        # TODO : Should we remove the target genes that are also in tf_gene_list?
        _target_gene_list = []
        for gene in target_gene_list:
            if gene not in tf_gene_list:
                _target_gene_list.append(gene)
        
        query_1 = """
        // 1. 모든 Target과 TF 노드를 가져옵니다.
        UNWIND $targetList AS targetName
        MATCH (target:protein {name: targetName})
        WITH collect(target) AS targets
        
        UNWIND $tfList AS tfName
        MATCH (tf:protein {name: tfName})
        WITH targets, collect(tf) AS tfNodes
        
        // 2. Target과 TF의 모든 쌍을 만들고, 경로 존재 여부를 OPTIONAL MATCH로 확인합니다.
        // 경로가 없어도 결과 행이 유지됩니다.
        UNWIND targets AS target
        UNWIND tfNodes AS tf
        """
        query_2 = f"""
        OPTIONAL MATCH path = allShortestPaths((target)-[:DOWNREGULATE|UPREGULATE*1..{max_path_length}]->(tf))

        // 3. Target별로 집계합니다.
        WITH target,
            // CASE 문을 사용해 경로가 없는(path IS NULL) TF의 이름만 수집합니다.
            collect(CASE WHEN path IS NULL THEN tf.name ELSE null END) AS uncovered_tfs,
            
            // 경로가 있는(path IS NOT NULL) TF의 개수만 셉니다.
            count(DISTINCT CASE WHEN path IS NOT NULL THEN tf ELSE null END) AS total_tf_coverage,
            
            // 경로가 있는 경우에만 pathDistance와 pathLength를 계산하고 평균을 냅니다.
            avg(CASE WHEN path IS NOT NULL THEN reduce(totalDistance = 0.0, r IN relationships(path) | totalDistance + (1 - r.score)) ELSE null END) AS avg_distance,
            avg(length(path)) AS avg_path_length

        // 4. 최종 결과를 반환합니다.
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
        
        # TODO : Should we remove the target genes that are also in tf_gene_list?
        _target_gene_list = []
        for gene in target_gene_list:
            if gene not in tf_gene_list:
                _target_gene_list.append(gene)
        
        query_1 = """
        // 1. 모든 타겟과 TF 쌍을 조합합니다.
        UNWIND $targetList AS targetName
        UNWIND $tfList AS tfName

        // 2. 해당 이름의 프로틴 노드를 찾습니다.
        MATCH (target:protein {name: targetName})
        MATCH (tf:protein {name: tfName})
        """

        query_2 = f"""
        // 3. 타겟에서 TF로 가는 모든 최단 경로를 찾습니다.
        // allShortestPaths는 모든 최단 경로를 별도의 행으로 반환합니다.
        OPTIONAL MATCH path = allShortestPaths((target)-[:DOWNREGULATE|UPREGULATE*1..{max_path_length}]->(tf))
        """

        query_3 = """
        // 4. 각 경로에 대한 상세 정보와 총 점수를 계산합니다.
        WITH target.name AS Target, tf.name AS TF,
            CASE
                WHEN path IS NOT NULL THEN
                    // 경로의 모든 엣지(관계)의 score를 합산합니다.
                    reduce(score_sum = 0.0, r IN relationships(path) | score_sum + r.score)
                ELSE
                    0.0 // 경로가 없으면 점수는 0
            END AS path_score,
            CASE
                WHEN path IS NOT NULL THEN
                    // 경로의 노드와 관계 정보를 포함하는 리스트를 만듭니다.
                    [idx IN range(0, size(nodes(path)) - 2) | {
                        start_node_name: nodes(path)[idx].name,
                        relationship_type: type(relationships(path)[idx]),
                        mechanism: relationships(path)[idx].mechanism,
                        end_node_name: nodes(path)[idx+1].name
                    }]
                ELSE
                    []
            END AS Path_list

        // 5. 계산된 path_score를 기준으로 내림차순(높은 점수 우선)으로 정렬합니다.
        // 이 정렬은 동일한 Target과 TF 쌍에 대한 여러 경로가 있을 때, 점수가 높은 경로가 먼저 반환되게 합니다.
        ORDER BY path_score DESC

        // 6. 최종 결과를 반환합니다.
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
                
                # TODO : Should we utilize the path score?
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
