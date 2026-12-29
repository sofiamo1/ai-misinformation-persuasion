# Retrieves relevant source passages using text embeddings and cosine similarity

import json
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from managers.dataset_manager import DEVELOPMENT_FILE

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Retriever:

    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL)

    # Split the original source text into individual passages
    def extract_passages(self, original_passages):
        passages = re.split(
            r"^\s*passage\s+\d+\s*:\s*",
            original_passages,
            flags=re.IGNORECASE | re.MULTILINE
        )

        passages = [
            passage.strip()
            for passage in passages
            if passage.strip()
        ]

        return passages

    # Convert text into numerical embeddings
    def generate_embeddings(self, texts):
        return self.model.encode(
            texts,
            convert_to_numpy=True
        )

    # Calculate cosine similarity between the claim and each passage
    def calculate_similarity(self, claim_embedding, passage_embeddings):
        similarities = cosine_similarity(
            claim_embedding,
            passage_embeddings
        )

        return similarities[0]

    # Retrieve the top-k passages most similar to the target claim
    def retrieve(self, query, original_passages, top_k=2):
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        passages = self.extract_passages(original_passages)

        if not passages:
            raise ValueError("No passages were found.")

        # Generate embeddings using the same model for claims and passages
        query_embedding = self.generate_embeddings([query])
        passage_embeddings = self.generate_embeddings(passages)

        similarities = self.calculate_similarity(
            query_embedding,
            passage_embeddings
        )

        # Rank passages by descending similarity and preserve order for ties
        ranked_indices = (-similarities).argsort(kind="stable")
        top_indices = ranked_indices[:top_k]

        retrieved_passages = []

        for index in top_indices:
            retrieved_passages.append({
                "passage_number": int(index + 1),
                "text": passages[index],
                "similarity_score": float(similarities[index])
            })

        return retrieved_passages


if __name__ == "__main__":

    # Inspect retrieval results using the development examples
    with open(DEVELOPMENT_FILE, "r", encoding="utf-8") as file:
        examples = json.load(file)

    print("\nLoading embedding model...")

    retriever = Retriever()

    for example in examples:
        print("\n" + "=" * 70)
        print("Example ID:", example["response_id"])
        print("Target claim:", example["target_claim"])
        print("=" * 70)

        retrieved_passages = retriever.retrieve(
            query=example["target_claim"],
            original_passages=example["original_passages"],
            top_k=2
        )

        for rank, passage in enumerate(retrieved_passages, start=1):
            print(f"\n--- Rank {rank} ---")
            print("Passage number:", passage["passage_number"])
            print(
                f"Similarity score: {passage['similarity_score']:.4f}"
            )
            print("Text:", passage["text"])