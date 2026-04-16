import ollama

from rag import RAGPipeline


class StudyMode:
    def __init__(self, rag_pipeline: RAGPipeline):
        self.rag = rag_pipeline
        self.llm_model = rag_pipeline.llm_model

    def generate_question(self, topic: str = None) -> str:
        """Genera una domanda di studio basata sui contenuti del DB."""
        if topic:
            query = f"Argomento: {topic}"
        else:
            query = "concetti importanti discussi nelle conversazioni"

        context_chunks = self.rag.retrieve(query, limit=3)
        context_text = "\n\n".join([c['content'] for c in context_chunks])

        prompt = f"""Sei un tutor che crea domande per aiutare lo studente a ripassare.
Basandoti ESCLUSIVAMENTE sul contesto fornito, genera una domanda aperta che richieda una spiegazione.

Contesto:
{context_text}

Genera una sola domanda chiara e in italiano:"""

        try:
            response = ollama.generate(model=self.llm_model, prompt=prompt)
            return response['response'].strip()
        except Exception as e:
            return f"Errore: {e}"

    def evaluate_answer(self, question: str, user_answer: str, context_chunks: list = None) -> str:
        """Valuta la risposta dell'utente rispetto al contesto."""
        if not context_chunks:
            context_chunks = self.rag.retrieve(question, limit=3)

        context_text = "\n\n".join([c['content'] for c in context_chunks])

        prompt = f"""Sei un tutor che valuta le risposte di uno studente.
Confronta la risposta fornita con il contesto di riferimento e fornisci un feedback costruttivo.

Contesto di riferimento:
{context_text}

Domanda: {question}
Risposta dello studente: {user_answer}

Il tuo feedback (in italiano, evidenzia punti di forza, eventuali mancanze e suggerimenti):"""

        try:
            response = ollama.generate(model=self.llm_model, prompt=prompt)
            return response['response'].strip()
        except Exception as e:
            return f"Errore nella valutazione: {e}"