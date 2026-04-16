import os
from urllib.parse import urlparse

import weaviate
import weaviate.classes.config as wc
from weaviate.embedded import EmbeddedOptions


class WeaviateClient:
    def __init__(self):
        weaviate_url = os.getenv("WEAVIATE_URL", "").strip()
        self.mode = "embedded"
        self.target = "embedded"

        if weaviate_url:
            parsed_url = urlparse(
                weaviate_url if "://" in weaviate_url else f"http://{weaviate_url}"
            )
            host = parsed_url.hostname or "localhost"
            port = parsed_url.port or 8080
            grpc_port = int(os.getenv("WEAVIATE_GRPC_PORT", "50051"))

            self.client = weaviate.connect_to_local(
                host=host,
                port=port,
                grpc_port=grpc_port,
            )
            self.mode = "remote"
            self.target = f"http://{host}:{port}"
        else:
            self.client = weaviate.WeaviateClient(
                embedded_options=EmbeddedOptions(),
                additional_headers={
                    "X-OpenAI-Api-Key": os.getenv("OPENAI_API_KEY", "")
                }
            )
            self.client.connect()

        self._ensure_schema()

    def _ensure_schema(self):
        if not self.client.collections.exists("ChatChunk"):
            self.client.collections.create(
                name="ChatChunk",
                properties=[
                    wc.Property(name="content", data_type=wc.DataType.TEXT),
                    wc.Property(name="timestamp", data_type=wc.DataType.DATE),
                    wc.Property(name="topic", data_type=wc.DataType.TEXT),
                    wc.Property(name="source", data_type=wc.DataType.TEXT),
                    wc.Property(name="chunk_index", data_type=wc.DataType.INT),
                ],
                vectorizer_config=wc.Configure.Vectorizer.none(),
            )

    def get_collection(self):
        return self.client.collections.get("ChatChunk")

    def get_connection_info(self):
        return {
            "mode": self.mode,
            "target": self.target,
        }

    def close(self):
        self.client.close()