import os
import random
import sys
from typing import List

import requests


API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
DIM = int(os.getenv("DIM", "128"))
NUM_VECS = int(os.getenv("NUM_VECS", "1000"))
TOP_K = int(os.getenv("TOP_K", "5"))


def randvec(dim: int) -> List[float]:
    return [random.random() for _ in range(dim)]


def main() -> int:
    # Health
    r = requests.get(f"{API_URL}/health", timeout=10)
    r.raise_for_status()
    print("Health:", r.json())

    # Insert
    vectors = [randvec(DIM) for _ in range(NUM_VECS)]
    r = requests.post(f"{API_URL}/insert", json={"vectors": vectors}, timeout=60)
    r.raise_for_status()
    print("Inserted:", r.json())

    # Search
    queries = [randvec(DIM) for _ in range(3)]
    r = requests.post(
        f"{API_URL}/search",
        json={"query_vectors": queries, "top_k": TOP_K},
        timeout=30,
    )
    r.raise_for_status()
    print("Search results:", r.json())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())


