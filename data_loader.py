from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "BAAI/bge-base-en-v1.5"
EMBED_DIM = 768

splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)

# Lazily-loaded singleton so the model isn't downloaded/loaded at import time.
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def load_chunk_pdf(path: str) -> list[str]:
    docs = PDFReader().load_data(path)
    texts = [d.text for d in docs if getattr(d, "text", None)]
    chunks: list[str] = []
    for t in texts:
        chunks.extend(splitter.split_text(t))
    return chunks


def embed_text(texts: list[str]) -> list[list[float]]:
    model = _get_model()
    # normalize_embeddings=True so cosine distance in Qdrant works on unit vectors.
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def load_and_embed_pdf(path: str) -> tuple[list[str], list[list[float]]]:
    chunks = load_chunk_pdf(path)
    vectors = embed_text(chunks)
    return chunks, vectors


def load_and_embed_pdfs(paths: list[str]) -> tuple[list[str], list[list[float]]]:
    chunks: list[str] = []
    vectors: list[list[float]] = []
    for p in paths:
        c, v = load_and_embed_pdf(p)
        chunks.extend(c)
        vectors.extend(v)
    return chunks, vectors
