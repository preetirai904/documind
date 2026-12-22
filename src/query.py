"""
DocuMind - RAG Query Engine
Loads a persisted FAISS index, retrieves the most relevant chunks for a
user question, and generates a source-grounded answer using an LLM.

Usage:
    python src/query.py --index_dir index/ --question "What is the refund policy?"
    python src/query.py --index_dir index/          # interactive chat mode
"""
import argparse
import os

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

PROMPT_TEMPLATE = """You are a precise assistant that answers questions ONLY using the
provided context. If the context does not contain the answer, say you don't know
instead of guessing.

Context:
{context}

Question: {question}

Answer (cite which source/page each fact comes from where possible):"""


def load_retriever(index_dir: str, k: int = 4):
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.load_local(
        index_dir, embeddings, allow_dangerous_deserialization=True
    )
    return vectorstore.as_retriever(search_kwargs={"k": k})


def format_docs(docs):
    parts = []
    for d in docs:
        source = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "?")
        if isinstance(page, int):
            page += 1  # PDF loader counts pages from 0
        parts.append(f"[{source} - page {page}]\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


def build_chain(retriever, model_name: str = "gpt-4o-mini"):
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    llm = ChatOpenAI(model=model_name, temperature=0)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


def answer_question(chain, question: str) -> str:
    return chain.invoke(question)


def main():
    parser = argparse.ArgumentParser(description="Query the DocuMind RAG index.")
    parser.add_argument("--index_dir", default="index", help="Folder containing the FAISS index")
    parser.add_argument("--question", default=None, help="Single question to ask (omit for chat mode)")
    parser.add_argument("--k", type=int, default=4, help="Number of chunks to retrieve")
    parser.add_argument("--model", default="gpt-4o-mini", help="Chat model to use")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY not set. Add it to a .env file (see .env.example).")

    retriever = load_retriever(args.index_dir, k=args.k)
    chain = build_chain(retriever, model_name=args.model)

    if args.question:
        print(answer_question(chain, args.question))
        return

    print("DocuMind ready. Type a question (or 'exit' to quit).")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        print(f"\nDocuMind: {answer_question(chain, question)}")


if __name__ == "__main__":
    main()
