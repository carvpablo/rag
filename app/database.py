import os

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")


def get_connection(use_vector: bool = True) -> psycopg.Connection:
    conn = psycopg.connect(DATABASE_URL)
    if use_vector:
        register_vector(conn)
    return conn


def init_db() -> None:
    # use_vector=False porque na 1ª execução a extensão ainda pode não existir
    with get_connection(use_vector=False) as conn, conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute("""
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id SERIAL PRIMARY KEY,
                    source_file TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding vector(384) NOT NULL
                );
            """)


if __name__ == "__main__":
    init_db()
    print("Banco inicializado com sucesso!")
