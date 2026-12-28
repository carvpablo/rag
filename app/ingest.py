import pypdf
from sentence_transformers import SentenceTransformer

from .config import settings
from .database import get_connection

reader = pypdf.PdfReader("data/documento.pdf")

full_text = "\n".join(page.extract_text() or "" for page in reader.pages)


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap deve ser menor que chunk_size")

    chunks = []
    start = 0
    step = chunk_size - overlap

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start += step

    return chunks


chunks = chunk_text(full_text)
print(f"Total de chunks: {len(chunks)}")
print(chunks[0])

model = SentenceTransformer(settings.EMBEDDING_MODEL, local_files_only=True)
source_file = "data/documento.pdf"

with get_connection() as conn, conn.cursor() as cur:
    for chunk_index, chunk in enumerate(chunks):
        embedding = model.encode(chunk).tolist()
        cur.execute(
            """
            INSERT INTO document_chunks (source_file, chunk_index, content, embedding)
            VALUES (%s, %s, %s, %s)
            """,
            (source_file, chunk_index, chunk, embedding),
        )

print(f"{len(chunks)} chunks inseridos com sucesso!")
