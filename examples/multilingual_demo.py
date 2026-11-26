"""Multilingual semantic retrieval demo using EmbeddingGemma 2.

Demonstrates cross-lingual and native semantic matching across English,
Urdu, and Arabic documents on local hardware.
"""

from __future__ import annotations

from embed_search.embedder import EmbeddingGemmaEmbedder


def main() -> None:
    embedder = EmbeddingGemmaEmbedder(text_only=True)
    print(f"Loaded {embedder.model_name} ({embedder.embedding_dim}d) on {embedder.device}\n")

    documents = [
        "Jetpack Compose is Android's modern declarative UI toolkit for building native interfaces.",
        "ڈیٹا سائنس اور مشین لرننگ کی مدد سے بڑے ڈیٹا سیٹس سے مفید معلومات نکالی جاتی ہیں۔",
        "هذا المستند يشرح أساسيات تطوير تطبيقات أندرويد باستخدام لغة كوتلن.",
    ]
    titles = ["android-ui", "data-science-urdu", "kotlin-android-arabic"]

    queries = [
        "What toolkit is used for modern declarative Android UI?",
        "بڑے ڈیٹا سے معلومات نکالنے کے لیے کون سے شعبے استعمال ہوتے ہیں؟",
        "عن ماذا يتحدث مستند كوتلن؟",
    ]

    doc_vectors = embedder.encode_documents(documents, titles=titles)

    for query in queries:
        q_vec = embedder.encode_query(query, task="search")
        scores = doc_vectors @ q_vec
        best_idx = int(scores.argmax())
        print(f"Query:  {query}")
        print(f"Match:  [{titles[best_idx]}] {documents[best_idx]}")
        print(f"Score:  {scores[best_idx]:.4f}\n")


if __name__ == "__main__":
    main()
