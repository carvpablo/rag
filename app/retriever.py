from sentence_transformers import SentenceTransformer

from .config import settings
from .database import get_connection

pergunta_do_usuario = "Como funciona as férias e as folgas na empresa?"

model = SentenceTransformer(settings.EMBEDDING_MODEL, local_files_only=True)


def search_similar_chunks(query: str, top_k: int = 3) -> list[dict]:
    embedding = model.encode(query).tolist()
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
            chunk_index,
            content,
            1 - (embedding <=> %s::vector) AS similarity
            FROM document_chunks
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
            """,
            (embedding, embedding, top_k),
        )
        rows = cur.fetchall()

    return [
        {
            "chunk_index": row[0],
            "content": row[1],
            "similarity": float(row[2]),
        }
        for row in rows
    ]


if __name__ == "__main__":
    print(search_similar_chunks(pergunta_do_usuario))
