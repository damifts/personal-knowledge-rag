import argparse
import json
import os
from typing import Any, Dict, List

from pypdf import PdfReader

from weaviate_client import WeaviateClient
from utils import (
    Embedder,
    chunk_text,
    clean_text,
    get_rfc3339_timestamp,
    unix_to_rfc3339_timestamp,
)


def parse_chatgpt_export(file_path: str) -> List[Dict[str, Any]]:
    """
    Estrae i messaggi da un export ChatGPT.
    Formato tipico: array di conversazioni, ognuna con 'mapping' o 'messages'.
    Qui assumiamo un formato semplificato: una lista di conversazioni con 'title', 'create_time', e 'messages'.
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    messages = []
    if isinstance(data, list):
        conversations = data
    elif isinstance(data, dict) and "conversations" in data:
        conversations = data["conversations"]
    else:
        conversations = [data]

    for conv in conversations:
        conv_id = conv.get("id", conv.get("conversation_id", "unknown"))
        title = conv.get("title", "No Title")
        create_time = conv.get("create_time", conv.get("created_at"))
        msgs = conv.get("messages", [])
        if not msgs and "mapping" in conv:
            mapping = conv["mapping"]
            msgs = []
            for node in mapping.values():
                if node.get("message") and node["message"].get("content"):
                    parts = node["message"]["content"].get("parts", [])
                    if parts:
                        role = node["message"]["author"]["role"]
                        content = " ".join(parts)
                        msgs.append({
                            "role": role,
                            "content": content,
                            "create_time": node["message"].get("create_time")
                        })

        for msg in msgs:
            content = msg.get("content", "")
            if not content:
                continue
            role = msg.get("role", "user")
            timestamp = msg.get("create_time") or create_time
            if timestamp:
                try:
                    timestamp_iso = unix_to_rfc3339_timestamp(timestamp)
                except Exception:
                    timestamp_iso = get_rfc3339_timestamp()
            else:
                timestamp_iso = get_rfc3339_timestamp()

            messages.append({
                "role": role,
                "content": clean_text(content),
                "timestamp": timestamp_iso,
                "source": conv_id,
                "topic": title
            })
    return messages


def parse_pdf_input(input_path: str) -> List[Dict[str, Any]]:
    messages = []
    pdf_files: List[str] = []

    if os.path.isdir(input_path):
        pdf_files = [
            os.path.join(input_path, filename)
            for filename in os.listdir(input_path)
            if filename.lower().endswith(".pdf")
        ]
    elif input_path.lower().endswith(".pdf"):
        pdf_files = [input_path]

    for pdf_file in pdf_files:
        reader = PdfReader(pdf_file)
        text_parts = []
        for page in reader.pages:
            extracted_text = page.extract_text() or ""
            if extracted_text:
                text_parts.append(extracted_text)

        content = clean_text(" ".join(text_parts))
        if not content:
            continue

        messages.append({
            "role": "document",
            "content": content,
            "timestamp": get_rfc3339_timestamp(),
            "source": os.path.basename(pdf_file),
            "topic": os.path.splitext(os.path.basename(pdf_file))[0],
        })

    return messages


def ingest(file_path: str, input_type: str = "chatgpt"):
    print("Parsing export...")
    if input_type == "pdf":
        messages = parse_pdf_input(file_path)
    else:
        messages = parse_chatgpt_export(file_path)

    print(f"Found {len(messages)} messages.")

    embedder = Embedder()
    client = WeaviateClient()
    collection = client.get_collection()

    print("Chunking and embedding...")
    with collection.batch.dynamic() as batch:
        for msg in messages:
            chunks = chunk_text(msg["content"])
            for i, chunk in enumerate(chunks):
                vector = embedder.embed([chunk])[0]
                batch.add_object(
                    properties={
                        "content": chunk,
                        "timestamp": msg["timestamp"],
                        "topic": msg["topic"],
                        "source": msg["source"],
                        "chunk_index": i,
                    },
                    vector=vector
                )
        print(f"Inserted {batch.number_errors} errors, {batch.number_objects} objects.")

    client.close()
    print("Ingestion complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", help="Path to a ChatGPT export JSON file or PDF folder")
    parser.add_argument(
        "--type",
        choices=["chatgpt", "pdf"],
        default="chatgpt",
        help="Input type to ingest",
    )
    args = parser.parse_args()
    ingest(args.input_path, args.type)