"""
Step 1. Collect candidate reference triples (s, r, o*) from Wikidata.

For every new target entity o* of an edit dataset, query Wikidata for triples whose
object is o* and whose relation is one of the relations in `relation_dict.json`.

Output format (list, one item per unique target entity):
    {"object_name": str, "object_id": str,
     "triples": [{"subject", "subject_id", "relation", "relation_id"}, ...]}
"""
import argparse
import json
import os
import time
from multiprocessing import Pool, cpu_count

from SPARQLWrapper import JSON, SPARQLWrapper
from tqdm import tqdm

RELATION_DICT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "relation_dict.json")
with open(RELATION_DICT_PATH, "r") as f:
    RELATION_DICT = json.load(f)

SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"
USER_AGENT = "STEAM-reference-triples/1.0 (https://github.com/GY-Jeong/STEAM)"


def execute_sparql_query(relation_id, object_id, limit, max_retries=5):
    """
    Returns up to `limit` triples (?subject, relation_id, object_id).
    """
    sparql = SPARQLWrapper(SPARQL_ENDPOINT, agent=USER_AGENT)
    sparql.setQuery(f"""
        SELECT DISTINCT ?subject ?subjectLabel ?property ?propertyLabel WHERE {{
            VALUES (?predicate) {{(wdt:{relation_id})}}
            VALUES (?item) {{(wd:{object_id})}}
            ?subject ?predicate ?item .
            ?property wikibase:directClaim ?predicate .
            SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
        }}
        LIMIT {limit}
    """)
    sparql.setReturnFormat(JSON)

    delay = 1
    for retry_count in range(1, max_retries + 1):
        try:
            results = sparql.query().convert()
            triples = []
            for result in results["results"]["bindings"]:
                triples.append({
                    "subject": result.get("subjectLabel", {}).get("value", "No Label"),
                    "subject_id": result.get("subject", {}).get("value", "").split("/")[-1],
                    "relation": result.get("propertyLabel", {}).get("value", "No Label"),
                    "relation_id": result.get("property", {}).get("value", "").split("/")[-1],
                })
            return triples
        except Exception as e:
            print(f"Error executing SPARQL for object_id: {object_id}, relation_id: {relation_id}: {e}")
            print(f"Retry attempt {retry_count} of {max_retries}")
            time.sleep(delay)  # exponential backoff
            delay *= 2
    print(f"Max retries ({max_retries}) reached. Returning empty list.")
    return []


def process_object_id(args):
    object_id, object_name, limit = args
    all_triples = []
    for relation_id in RELATION_DICT.keys():
        all_triples.extend(execute_sparql_query(relation_id, object_id, limit))
    return {
        "object_name": object_name,
        "object_id": object_id,
        "triples": all_triples,
    }


def main(args):
    with open(args.input, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    # Unique new target entities of the edit requests
    unique_objects = sorted({
        (entry["requested_rewrite"]["target_new"]["id"], entry["requested_rewrite"]["target_new"]["str"])
        for entry in dataset
    })
    print(f"Collecting triples for {len(unique_objects)} target entities")

    tasks = [(object_id, object_name, args.limit) for object_id, object_name in unique_objects]
    with Pool(args.num_workers) as pool:
        all_results = list(tqdm(pool.imap_unordered(process_object_id, tasks), total=len(tasks)))

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=4)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="../data/counterfact_plus.json",
                        help="Edit dataset in CounterFact format (requested_rewrite.target_new.{id,str}).")
    parser.add_argument("--output", default="./outputs/counterfact_plus_triples.json")
    parser.add_argument("--limit", type=int, default=500, help="Maximum number of triples per relation.")
    parser.add_argument("--num_workers", type=int, default=max(cpu_count() // 2, 1),
                        help="Number of parallel processes (keep it small to respect the Wikidata rate limit).")
    main(parser.parse_args())
