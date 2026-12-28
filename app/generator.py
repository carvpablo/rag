from openai import OpenAI

from .config import settings
from .retriever import search_similar_chunks

SYSTEM_PROMPT = "Você é um assistente especialista no documento fornecido. Responda à pergunta do usuário usando APENAS as informações presentes nos trechos de contexto abaixo. Se a resposta não estiver claramente nos trechos, diga: 'Não encontrei essa informação no documento.' Sempre indique qual número de trecho embasou sua resposta."

client = OpenAI(api_key=settings.GROQ_API_KEY, base_url=settings.GROQ_BASE_URL)


def answer_question(question: str) -> dict:
    search = search_similar_chunks(question)
    context = "\n\n".join(
        f"[Trecho {i} - Chunk #{chunk['chunk_index']}]\n{chunk['content']}"
        for i, chunk in enumerate(search, start=1)
    )

    user_input = f"""Trechos de contexto:
    {context}

    Pergunta do usuário:
    {question}"""

    response = client.responses.create(
        input=user_input,
        model=settings.MODEL_NAME,
        temperature=0.0,
        instructions=SYSTEM_PROMPT,
    )

    return {"answer": response.output_text, "sources": search}
