import numpy as np
from typing import List, Dict, Any, Union
from sentence_transformers import SentenceTransformer
import os

# ==========================================
# 1. RAW VECTOR SIMILARITY FUNCTIONS (NumPy)
# ==========================================

def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Normalize a vector or a matrix of vectors along axis -1 to unit norm."""
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    norm = np.where(norm == 0, 1e-12, norm)  # Avoid division by zero
    return vector / norm

def compute_cosine_similarity(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Computes cosine similarity between 1D vector u and 2D matrix of vectors v."""
    u_norm = l2_normalize(u)
    v_norm = l2_normalize(v)
    return np.dot(v_norm, u_norm)

def compute_euclidean_distance(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Computes Euclidean (L2) distance between 1D vector u and 2D matrix v."""
    return np.linalg.norm(v - u, axis=1)

def compute_dot_product(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Computes raw unnormalized dot product."""
    return np.dot(v, u)

# ==========================================
# 2. SEARCH ENGINE ENGINE CLASS
# ==========================================

class SemanticSearchEngine:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initializes the search engine with a local sentence-transformer model.
        Default: all-MiniLM-L6-v2 (dim=384, fast inference).
        """
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.corpus_texts: List[str] = []
        self.corpus_metadata: List[Dict[str, Any]] = []
        self.corpus_embeddings: np.ndarray = np.empty((0, 384))

    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """
        Encodes and indexes a list of documents.
        Each document dict must have 'content' and optional metadata.
        """
        texts = [doc["content"] for doc in documents]
        print(f"Encoding {len(texts)} documents into dense vectors...")
        
        # sentence-transformers outputs normalized numpy arrays by default if requested
        embeddings = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        
        self.corpus_texts.extend(texts)
        self.corpus_metadata.extend(documents)
        
        if self.corpus_embeddings.size == 0:
            self.corpus_embeddings = embeddings
        else:
            self.corpus_embeddings = np.vstack([self.corpus_embeddings, embeddings])
            
        print(f"Index built! Total documents: {len(self.corpus_texts)}, Dimension: {self.corpus_embeddings.shape[1]}")

    def search(self, query: str, top_k: int = 3, metric: str = "cosine") -> List[Dict[str, Any]]:
        """
        Encodes query and retrieves top_k most similar items based on the chosen metric.
        """
        query_vector = self.model.encode(query, convert_to_numpy=True, normalize_embeddings=True)
        
        if metric == "cosine":
            scores = compute_cosine_similarity(query_vector, self.corpus_embeddings)
            # Higher score = more similar (sort descending)
            top_indices = np.argsort(scores)[::-1][:top_k]
        elif metric == "euclidean":
            scores = compute_euclidean_distance(query_vector, self.corpus_embeddings)
            # Lower distance = more similar (sort ascending)
            top_indices = np.argsort(scores)[:top_k]
        elif metric == "dot_product":
            scores = compute_dot_product(query_vector, self.corpus_embeddings)
            top_indices = np.argsort(scores)[::-1][:top_k]
        else:
            raise ValueError("Unsupported metric. Choose 'cosine', 'euclidean', or 'dot_product'.")

        results = []
        for idx in top_indices:
            results.append({
                "score": float(scores[idx]),
                "content": self.corpus_texts[idx],
                "metadata": self.corpus_metadata[idx]
            })
        return results

# ==========================================
# 3. VERIFICATION & RUNTIME DEMO
# ==========================================

if __name__ == "__main__":
    # Sample corpus containing both python code snippets and technical text
    code_corpus = [
        {
            "id": 1,
            "type": "code",
            "language": "python",
            "content": "def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target: return mid\n        elif arr[mid] < target: left = mid + 1\n        else: right = mid - 1\n    return -1"
        },
        {
            "id": 2,
            "type": "code",
            "language": "python",
            "content": "import jwt\n\ndef generate_access_token(user_id: str, secret_key: str) -> str:\n    payload = {'user_id': user_id, 'exp': datetime.utcnow() + timedelta(hours=1)}\n    return jwt.encode(payload, secret_key, algorithm='HS256')"
        },
        {
            "id": 3,
            "type": "code",
            "language": "python",
            "content": "import psycopg2\n\ndef create_db_connection(host, user, password, dbname):\n    return psycopg2.connect(host=host, user=user, password=password, dbname=dbname)"
        },
        {
            "id": 4,
            "type": "doc",
            "language": "text",
            "content": "FastAPI is a modern, fast (high-performance), web framework for building APIs with Python 3.8+ based on standard Python type hints."
        },
        {
            "id": 5,
            "type": "doc",
            "language": "text",
            "content": "A transformer model uses self-attention mechanisms to process tokens in parallel, replacing sequential recurrence found in RNNs."
        }
    ]

    engine = SemanticSearchEngine(model_name="all-MiniLM-L6-v2")
    engine.add_documents(code_corpus)

    test_queries = [
        "How do I create a JSON Web Token for authentication?",
        "Algorithm to find an element in a sorted list in O(log n)",
        "PostgreSQL database connection helper"
    ]

    for q in test_queries:
        print(f"\n==========================================")
        print(f"QUERY: '{q}'")
        print(f"==========================================")
        hits = engine.search(q, top_k=1, metric="cosine")
        for rank, hit in enumerate(hits, 1):
            print(f"[Rank {rank}] Cosine Similarity: {hit['score']:.4f}")
            print(f"Content:\n{hit['content']}\n")