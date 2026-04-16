import os

import ollama

from utils import Embedder
from weaviate_client import WeaviateClient


class RAGPipeline:
    def __init__(self, llm_model: str | None = None):
        self.weaviate = WeaviateClient()
        self.collection = self.weaviate.get_collection()
        self.embedder = Embedder()
        self.llm_model = llm_model or os.getenv("OLLAMA_MODEL", "llama3.2")

    def retrieve(self, query: str, limit: int = 5) -> list:
        """Recupera i chunk più rilevanti dalla query."""
        query_vector = self.embedder.embed_query(query)
        response = self.collection.query.near_vector(
            near_vector=query_vector,
            limit=limit,
            return_properties=["content", "timestamp", "topic", "source"],
        )
        return [obj.properties for obj in response.objects]

    def generate_answer(self, query: str, context_chunks: list) -> str:
        """Genera una risposta usando il contesto recuperato."""
        if not context_chunks:
            return "Non ho informazioni sufficienti."

        context_text = "\n\n".join(
            [
                f"[Topic: {c.get('topic', 'N/A')} | Source: {c.get('source', 'N/A')} | Timestamp: {c.get('timestamp', 'N/A')}]\n{c.get('content', '')}"
                for c in context_chunks
            ]
        )
        prompt = f"""Rispondi ESCLUSIVAMENTE basandoti sul contesto fornito. Se la risposta non e presente nel contesto, rispondi esattamente: "Non ho informazioni sufficienti".

Contesto:
{context_text}

Domanda: {query}

Risposta (in italiano, concisa e basata solo sul contesto):"""

        try:
            response = ollama.generate(model=self.llm_model, prompt=prompt)
            return response['response'].strip()
        except Exception as e:
            return f"Errore nella generazione: {e}. Assicurati che Ollama sia in esecuzione con il modello {self.llm_model}."

    def ask(self, query: str) -> dict:
        """Esegue l'intera pipeline RAG: retrieve + generate."""
        context = self.retrieve(query, limit=5)
        answer = self.generate_answer(query, context)
        return {
            "answer": answer,
            "sources": context
        }
