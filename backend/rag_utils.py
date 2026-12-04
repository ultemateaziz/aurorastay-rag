import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI

load_dotenv()

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = (
    "You are an internal assistant for AuroraStay Hotels staff. "
    "Answer the question ONLY using the provided policy context. "
    "If the answer is not in the context, say you do not have enough information. "
    "Be concise, accurate, and cite the source document name."
)


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def load_markdown_docs(md_dir: Path) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(md_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        docs.append(Document(page_content=text, metadata={"source": path.name}))
    return docs


def chunk_documents(
    docs: list[Document], chunk_size: int = 800, chunk_overlap: int = 150
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )
    return splitter.split_documents(docs)


def build_vector_db(md_dir: Path, index_dir: Path) -> FAISS:
    docs = load_markdown_docs(md_dir)
    chunks = chunk_documents(docs)
    db = FAISS.from_documents(chunks, get_embeddings())
    index_dir.mkdir(parents=True, exist_ok=True)
    db.save_local(str(index_dir))
    print(f"Indexed {len(chunks)} chunks from {len(docs)} documents -> {index_dir}")
    return db


def load_vector_db(index_dir: Path) -> FAISS:
    return FAISS.load_local(
        str(index_dir), get_embeddings(), allow_dangerous_deserialization=True
    )


def retrieve(db: FAISS, query: str, k: int = 4) -> list[Document]:
    return db.similarity_search(query, k=k)


def generate(query: str, contexts: list[Document]) -> str:
    context_text = "\n\n---\n\n".join(
        f"[{doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc in contexts
    )
    client = OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_API_BASE") or None,
    )
    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {query}"},
        ],
    )
    return response.choices[0].message.content or ""


def rag_pipeline(db: FAISS, query: str, k: int = 4) -> dict:
    docs = retrieve(db, query, k=k)
    answer = generate(query, docs)
    return {
        "question": query,
        "answer": answer,
        "sources": [
            {"source": d.metadata.get("source"), "content": d.page_content}
            for d in docs
        ],
    }


if __name__ == "__main__":
    index_path = Path("faiss_index")
    db = build_vector_db(Path("datasets_md"), index_path)
    result = rag_pipeline(db, "What is the standard check-in and check-out time?")
    print("\nAnswer:\n", result["answer"])
    print("\nSources:", [s["source"] for s in result["sources"]])
