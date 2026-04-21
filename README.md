# Personal Knowledge RAG

Sistema RAG (Retrieval-Augmented Generation) personale basato su export ChatGPT, PDF e DOCX. Funziona interamente in locale, senza necessità di API esterne (eccetto Ollama per il modello LLM).

## ⚡ Quick Start

```bash
uv sync
docker-compose up -d  # opzionale
uv run streamlit run app.py --server.fileWatcherType none
```

## 🚀 Prerequisiti

- [Python 3.10+](https://www.python.org/downloads/)
- [uv](https://docs.astral.sh/uv/) (gestore pacchetti unificato)
- [Ollama](https://ollama.com/) con modello `llama3.2` (o altro a scelta)
- *(Opzionale)* [Docker](https://www.docker.com/) per eseguire Weaviate in container

## 🔧 Installazione

### 1. Clona il repository

```bash
git clone https://github.com/tuo-username/personal-knowledge-rag.git
cd personal-knowledge-rag
```

### 2. Crea e sincronizza l'ambiente virtuale

```bash
uv sync
```

### 3. Configura le variabili d'ambiente

```bash
cp .env.example .env
```

Apri `.env` e personalizza i valori se necessario:
- `WEAVIATE_URL`: lascia vuoto per Weaviate embedded, o `http://localhost:8080` per Docker
- `OLLAMA_MODEL`: modello Ollama da usare (default: `llama3.2`)

### 4. *(Opzionale)* Avvia Weaviate con Docker

```bash
docker-compose up -d
```

Se non usi Docker, il database Weaviate girerà embedded (automaticamente).

### 5. Avvia Ollama

In un terminale separato:

```bash
ollama serve
```

Se non hai ancora il modello, scaricalo:

```bash
ollama pull llama3.2
```

## 🏃 Utilizzo

### Modalità A: Ingestione da linea di comando (ChatGPT export)

```bash
uv run python ingest.py path/to/chatgpt_export.json
```

Per ingestire una cartella di PDF:

```bash
uv run python ingest.py path/to/pdf_folder --type pdf
```

### Modalità B: Caricamento via interfaccia Streamlit

1. Avvia l'app:

```bash
uv run streamlit run app.py --server.fileWatcherType none
```

2. Apri il browser a `http://localhost:8501`

3. Usa la sidebar per caricare uno o più file PDF o DOCX

4. Clicca **Processa Documenti** per indicizzarli nel database

### Modalità Chat

Fai domande sui tuoi documenti. Il sistema:
- Recupera i passaggi più rilevanti dal database
- Genera una risposta basata esclusivamente su quel contesto
- Mostra le fonti usate per la risposta

### Modalità Studio

Genera domande di ripasso dai tuoi documenti e ricevi valutazioni automatiche sulle tue risposte (sempre basate sul contesto caricato).

## 🧪 Test rapido

Senza upload di documenti tuoi:

1. Carica il file `sample_export.json` tramite l'interfaccia (contiene 2 conversazioni di esempio)
2. Fai una domanda come: *"Cosa sono i decoratori in Python?"*
3. Il sistema recupererà i passaggi pertinenti e genererà una risposta

## ⚙️ Configurazione avanzata

### Cambia il modello Ollama

Ad esempio, per usare `llama3.1:8b`:

```bash
ollama pull llama3.1:8b
```

Poi in `.env`:

```env
OLLAMA_MODEL=llama3.1:8b
```

### Usa Weaviate remoto (Docker)

Se preferisci Docker:

1. ```bash
   docker-compose up -d
   ```

2. In `.env`:
   ```env
   WEAVIATE_URL=http://localhost:8080
   ```

### Resetta il database

Se carichi nuovi dati e il vettore non si aggiorna:

```bash
rmdir /s /q weaviate_data
# Oppure su macOS/Linux:
# rm -rf weaviate_data
```

Poi reingerisci i dati.

## 📦 Architettura

- **Frontend**: Streamlit (interfaccia web)
- **RAG Pipeline**: LangChain (text splitting), SentenceTransformers (embeddings)
- **Database Vettoriale**: Weaviate (embedded per default)
- **LLM**: Ollama (qualsiasi modello supportato)
- **Formati supportati**: ChatGPT JSON exports, PDF, DOCX

## 🔍 Troubleshooting

### Weaviate non risponde

Verifica che sia in esecuzione:
```bash
curl http://localhost:8080
# Oppure con Docker:
docker ps
```

### Modello Ollama non trovato

```bash
ollama list  # Vedi quali modelli hai
ollama pull llama3.2  # Scarica il modello
```

### Errore di timestamp Weaviate

Se carichi dati vecchi, il db potrebbe avere timestamp non RFC3339. Resetta:
```bash
rm -rf weaviate_data  # Windows: rmdir /s /q weaviate_data
```

## 📄 Dipendenze principali

- **streamlit** (interfaccia)
- **weaviate-client** (database vettoriale)
- **langchain** (processing testo)
- **sentence-transformers** (embeddings locali)
- **ollama** (LLM)
- **pypdf** (lettura PDF)
- **python-docx** (lettura DOCX)

Vedi `pyproject.toml` per la lista completa.

## 🤝 Contributi

Progetto personale per la gestione della conoscenza. Suggerimenti e PR sono benvenuti.

## 📄 Licenza

MIT