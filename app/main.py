from fastapi import FastAPI
from pydantic import BaseModel

from .database import get_connection
from .generator import answer_question

app = FastAPI()


class Question(BaseModel):
    question: str


@app.post("/ask")
def call_agent(payload: Question):
    return answer_question(payload.question)


@app.get("chunks/count")
def get_chunks():
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM document_chunks;")
        count = cur.fetchone()[0]
    return {"count": count}
