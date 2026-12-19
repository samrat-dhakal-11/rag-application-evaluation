import os
from pinecone import Pinecone
from src.retriever import load_store
from langsmith import traceable

# Pinecone-hosted reranker (runs on Pinecone's servers, no local model download).
RERANK_MODEL = "bge-reranker-v2-m3"


class RerankingRetriever:
    def __init__(self, fetch_k=10, top_k=5):
        self.store = load_store()
        self.pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
        self.fetch_k = fetch_k   # how many the bi-encoder brings back (over-retrieve)
        self.top_k = top_k       # how many survive after reranking

    @traceable(run_type="retriever", name="RerankingRetriever")
    def invoke(self, query):
        # 1. OVER-RETRIEVE: fast bi-encoder, deliberately more than we need
        candidates = self.store.similarity_search(query, k=self.fetch_k)

        # 2. RERANK: send the query and chunk texts to Pinecone's cross-encoder
        docs = [doc.page_content for doc in candidates]
        result = self.pc.inference.rerank(
            model=RERANK_MODEL,
            query=query,
            documents=docs,
            top_n=self.top_k,
        )

        # 3. Results come back sorted by relevance. Each item's index
        #    points back to the original candidate.
        return [candidates[item.index] for item in result.data]