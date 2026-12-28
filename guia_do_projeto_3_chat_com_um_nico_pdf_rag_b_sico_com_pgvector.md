# Projeto 3: Chat com um Único PDF (RAG Básico com PostgreSQL + pgvector)

Este é o terceiro projeto prático da trilha de **AI Engineering**. Depois de aprender a extrair dados estruturados (Projeto 1) e a dar ferramentas reais ao modelo (Projeto 2), o objetivo aqui é conectar o LLM aos **seus próprios documentos privados** usando **RAG (*Retrieval-Augmented Generation*)** sem depender de frameworks de caixa-preta.

## 🎯 Objetivo do Exercício

Construir um sistema que lê **um único arquivo PDF** (ex.: um manual técnico, apostila ou documentação de biblioteca), divide o texto em blocos menores (*chunks*), transforma cada bloco em um vetor numérico (*embedding*), armazena no **PostgreSQL com a extensão `pgvector`** e responde perguntas do usuário trazendo apenas os trechos mais relevantes para o contexto do LLM.

## 🧠 Conceitos de AI Engineering Praticados

1. **Chunking (Quebra de Texto):** Por que não jogamos um PDF de 100 páginas inteiro no prompt (custo, latência e perda de precisão no meio do texto — *lost in the middle*) e como usar sobreposição (*overlap*) para não cortar frases ou ideias ao meio.
2. **Embeddings Vetoriais:** Como modelos transformam texto em listas de números (ex.: vetores de 384 ou 1536 dimensões) que representam o *significado semântico* da frase, e não apenas palavras-chave exatas.
3. **Busca por Similaridade de Cosseno (`pgvector`):** Como o PostgreSQL calcula a distância matemática (`<=>`) entre o vetor da pergunta do usuário e os vetores salvos no banco para encontrar os trechos mais próximos.
4. **Injeção de Contexto (Grounding):** Como montar o prompt final instruindo o LLM a responder **exclusivamente** com base nos trechos recuperados do PDF, reduzindo drasticamente alucinações.

> **Nota sobre Embeddings com Groq:** O Groq é especializado em inferência ultrarrápida de LLMs de chat/texto, mas não oferece endpoint de embeddings. Para este projeto, você tem duas opções excelentes e 100% gratuitas:
> * **Opção A (Recomendada — 100% Local e Offline):** Usar `sentence-transformers` com o modelo leve `all-MiniLM-L6-v2` (384 dimensões), que roda em CPU em segundos.
> * **Opção B (Via API):** Usar a API da OpenAI (`text-embedding-3-small`, 1536 dimensões) ou do Google Gemini (`text-embedding-004`).

## 📁 Estrutura de Pastas do Projeto

```text
pdf-rag-basic/
├── app/
│   ├── __init__.py
│   ├── config.py          # Configurações e variáveis de ambiente (.env)
│   ├── database.py        # Conexão PostgreSQL + criação da extensão pgvector e tabela
│   ├── ingest.py          # Leitura do PDF, chunking, embeddings e inserção no banco
│   ├── retriever.py       # Busca vetorial por similaridade de cosseno
│   ├── generator.py       # Chamada ao LLM (SDK OpenAI + Groq) com contexto injetado
│   └── main.py            # API FastAPI com endpoints /ingest e /ask
├── data/
│   └── documento.pdf      # Um PDF de sua escolha para testar (10 a 40 páginas idealmente)
├── docker-compose.yml     # Sobe o PostgreSQL já com pgvector instalado
├── .env                   # Chaves reais e URL do banco (NÃO subir no Git)
├── .env.example           # Modelo de variáveis de ambiente
├── pyproject.toml         # Dependências gerenciadas pelo uv
└── README.md              # Este guia
```

## 🚀 Passo a Passo de Implementação

### Etapa 0: Preparação do Ambiente e Banco Vetorial

1. Crie a pasta do projeto e instale as dependências:
   ```bash
   mkdir -p pdf-rag-basic/app pdf-rag-basic/data
   cd pdf-rag-basic
   uv init
   uv add fastapi "uvicorn[standard]" openai pypdf sentence-transformers "psycopg[binary]" pgvector pydantic pydantic-settings python-dotenv
   ```

2. Crie o `docker-compose.yml` na raiz para subir o PostgreSQL com a extensão `pgvector`:
   ```yaml
   services:
     db:
       image: pgvector/pgvector:pg16
       container_name: rag_pgvector
       environment:
         POSTGRES_USER: postgres
         POSTGRES_PASSWORD: postgrespassword
         POSTGRES_DB: rag_db
       ports:
         - "5432:5432"
       volumes:
         - pgdata:/var/lib/postgresql/data

   volumes:
     pgdata:
   ```
   Suba o banco com: `docker compose up -d`

3. Configure o `.env`:
   ```env
   GROQ_API_KEY="gsk_sua_chave_aqui"
   GROQ_BASE_URL="https://api.groq.com/openai/v1"
   MODEL_NAME="llama-3.3-70b-versatile"
   DATABASE_URL="postgresql://postgres:postgrespassword@localhost:5432/rag_db"
   EMBEDDING_MODEL="all-MiniLM-L6-v2"
   ```

---

### Etapa 1: Configurar o Banco Vetorial (`app/database.py`)

**Meta:** Habilitar vetores no PostgreSQL e criar a tabela que vai guardar o texto + o embedding.

1. Conecte ao PostgreSQL usando `psycopg` e registre o adaptador do `pgvector` (`register_vector(conn)`).
2. Execute o SQL de inicialização:
   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;

   CREATE TABLE IF NOT EXISTS document_chunks (
       id SERIAL PRIMARY KEY,
       source_file TEXT NOT NULL,
       chunk_index INTEGER NOT NULL,
       content TEXT NOT NULL,
       embedding vector(384) NOT NULL  -- 384 dimensões para all-MiniLM-L6-v2
   );
   ```
   *(Se decidir usar `text-embedding-3-small` da OpenAI no futuro, mude `vector(384)` para `vector(1536)`).*

---

### Etapa 2: Pipeline de Ingestão (`app/ingest.py`)

**Meta:** Transformar o PDF bruto em linhas pesquisáveis no banco de dados.

Escreva um script que você possa rodar direto pelo terminal (`uv run python -m app.ingest`):

1. **Extração de texto:** Use `pypdf.PdfReader("data/documento.pdf")` para extrair o texto página por página.
2. **Chunking manual com sobreposição (*overlap*):**
   * Escreva uma função simples `chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]`.
   * *Por que o `overlap` importa?* Se uma informação importante começa no caractere 480 e termina no 530, o chunk seguinte começa no caractere 400 (`500 - 100`), garantindo que a frase inteira apareça em pelo menos um bloco.
3. **Geração de Embeddings:**
   * Carregue o modelo `SentenceTransformer(settings.embedding_model)`.
   * Para cada chunk, gere o vetor numérico (`model.encode(chunk).tolist()`).
4. **Persistência:** Insira cada chunk e seu respectivo vetor na tabela `document_chunks`.
5. **Inspecione o banco:** Conecte no PostgreSQL (DBeaver, pgAdmin ou `psql`) e rode `SELECT id, chunk_index, left(content, 60) FROM document_chunks LIMIT 5;` para ver seus dados gravados.

---

### Etapa 3: O Buscador Semântico (`app/retriever.py`)

**Meta:** Encontrar os 3 trechos mais relevantes para uma pergunta, **sem usar o LLM ainda**.

Crie a função `search_similar_chunks(query: str, top_k: int = 3) -> list[dict]`:

1. Gere o embedding da **pergunta** do usuário usando **exatamente o mesmo modelo** usado na ingestão (`all-MiniLM-L6-v2`).
2. Execute a query de distância de cosseno no `pgvector`:
   ```sql
   SELECT
       chunk_index,
       content,
       1 - (embedding <=> %s::vector) AS similarity
   FROM document_chunks
   ORDER BY embedding <=> %s::vector
   LIMIT %s;
   ```
   *(O operador `<=>` calcula a distância de cosseno; fazer `1 - distância` transforma o valor em uma nota de similaridade onde mais próximo de `1.0` significa mais parecido).*
3. **Teste isolado:** Rode a função com 2 ou 3 perguntas sobre o seu PDF e imprima os trechos retornados e suas notas de similaridade. Repare como a busca funciona mesmo quando você usa sinônimos que não aparecem literalmente no texto!

---

### Etapa 4: Juntando Busca + Geração (`app/generator.py`)

**Meta:** Fazer o LLM responder usando exclusivamente os trechos recuperados.

Crie a função `answer_question(question: str) -> dict`:

1. Chame `search_similar_chunks(question, top_k=3)`.
2. Formate os trechos recuperados em uma única string numerada:
   ```text
   [Trecho 1 - Chunk #12]
   Texto do primeiro trecho...

   [Trecho 2 - Chunk #15]
   Texto do segundo trecho...
   ```
3. Monte o `SYSTEM_PROMPT` com regras rígidas contra alucinação:
   > *"Você é um assistente especialista no documento fornecido. Responda à pergunta do usuário usando APENAS as informações presentes nos trechos de contexto abaixo. Se a resposta não estiver claramente nos trechos, diga: 'Não encontrei essa informação no documento.' Sempre indique qual número de trecho embasou sua resposta."*
4. Envie o `contexto` + `question` na mensagem `role: "user"` para o Groq via SDK da OpenAI com `temperature=0.0`.
5. Retorne tanto a `resposta` do LLM quanto a lista `fontes` (os trechos e scores de similaridade) para que você consiga auditar de onde veio a resposta.

---

### Etapa 5: Expor em FastAPI (`app/main.py`)

Crie duas rotas simples e teste tudo pelo Swagger (`/docs`):

1. `POST /ask`: Recebe `{"question": "..."}` e retorna `{"answer": "...", "sources": [...]}`.
2. `GET /chunks/count`: Rota utilitária que retorna quantos chunks estão salvos atualmente no `pgvector`.

## 🏆 Critérios de Conclusão (Checklist)

* [ ] O PostgreSQL com `pgvector` está rodando via Docker Compose e a tabela `document_chunks` contém os vetores do PDF.
* [ ] Consigo explicar por que o mesmo modelo de embedding precisa ser usado na ingestão (Step 2) e na consulta (Step 3).
* [ ] Quando faço uma pergunta sobre um assunto que **está** no PDF, o sistema traz os trechos certos e responde corretamente.
* [ ] Quando faço uma pergunta sobre algo que **não está** no PDF (ex.: *"Qual é a receita de bolo de cenoura?"*), o LLM recusa responder em vez de inventar.
* [ ] A resposta da API exibe os `sources` (trechos e similaridade) que o LLM leu para formular a resposta.

## 🔥 Desafios Extras (Opcional)

1. **Ajuste Fino de Chunking:** Teste ingerir o mesmo PDF com `chunk_size=200` vs `chunk_size=1000` e observe como isso muda a qualidade das respostas e o consumo de tokens.
2. **Filtro de Limiar (*Similarity Threshold*):** No `app/generator.py`, se o trecho mais próximo tiver `similarity < 0.35`, nem chame o LLM — retorne diretamente `"Não encontrei trechos relevantes no documento."` (isso economiza tokens e latência!).