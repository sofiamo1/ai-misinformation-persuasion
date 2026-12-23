import re
import json

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from managers.dataset_manager import DEVELOPMENT_FILE

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

class Retriever:

    def __init__(self):
        """Load the pretrained embedding model."""

        self.model = SentenceTransformer(EMBEDDING_MODEL)

    def extract_passages(self, original_passages):
        """Split source information into individual passages."""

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

    def generate_embeddings(self, texts):
        """Convert texts into numerical vectors."""

        return self.model.encode(
            texts,
            convert_to_numpy=True
        )

    def calculate_similarity(self, claim_embedding, passage_embeddings):
        """Calculate cosine similarity between claim and passages."""

        similarities = cosine_similarity(
            claim_embedding,
            passage_embeddings
        )

        return similarities[0]

    def retrieve(self, query, original_passages, top_k=2):
        """Retrieve the most relevant passages for a given query."""

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        passages = self.extract_passages(original_passages)

        if not passages:
            raise ValueError("No passages were found.")

        query_embedding = self.generate_embeddings([query])

        passage_embeddings = self.generate_embeddings(passages)

        similarities = self.calculate_similarity(
            query_embedding,
            passage_embeddings
        )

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