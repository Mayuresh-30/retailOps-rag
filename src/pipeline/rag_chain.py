
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser

from src.config import GROQ_API_KEY, LLM_MODEL
from src.pipeline.prompt import (
    CONTEXTUALIZE_QUESTION_PROMPT,
    RAG_PROMPT,
)
from src.retrieval.retriever import retrieve_documents


# --------------------------------------------------
# 1. FORMAT RETRIEVED DOCUMENTS
# --------------------------------------------------

def format_context(documents: list) -> str:

    if not documents:
        return "No relevant documents were retrieved."

    context_parts = []

    for document, score in documents:

        source = document.metadata.get(
            "source", "Unknown source"
        )

        chunk_index = document.metadata.get(
            "chunk_index", "Unknown"
        )

        context_parts.append(
            f"""
Source: {source}
Chunk: {chunk_index}
Content:
{document.page_content}
"""
        )

    return "\n\n---\n\n".join(context_parts)


# --------------------------------------------------
# 2. EXTRACT SOURCE INFORMATION
# --------------------------------------------------

def extract_sources(documents: list) -> list:

    sources = []

    for document, score in documents:

        sources.append(
            {
                "source": document.metadata.get(
                    "source", "Unknown source"
                ),
                "chunk_index": document.metadata.get(
                    "chunk_index", "Unknown"
                ),
                "content": document.page_content,
            }
        )

    return sources


# --------------------------------------------------
# 3. CONTEXTUALIZE FOLLOW-UP QUESTIONS
# --------------------------------------------------

def contextualize_question(
    question: str,
    chat_history: str,
    llm,
) -> str:

    if not chat_history or not chat_history.strip():
        return question

    chain = (
        CONTEXTUALIZE_QUESTION_PROMPT
        | llm
        | StrOutputParser()
    )

    standalone_question = chain.invoke(
        {
            "chat_history": chat_history,
            "question": question,
        }
    )

    standalone_question = standalone_question.strip()

    return standalone_question or question


# --------------------------------------------------
# 4. MAIN RAG QUESTION-ANSWERING FUNCTION
# --------------------------------------------------

def answer_question(
    question: str,
    vector_store,
    chat_history: str = "",
    llm=None,
) -> dict:

    # Validate input
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    question = question.strip()

    # Initialize LLM only when one was not provided
    if llm is None:

        if not GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is missing from configuration."
            )

        llm = ChatGroq(
            model=LLM_MODEL,
            temperature=0,
            api_key=GROQ_API_KEY,
            reasoning_format="hidden",
        )

    # Step 1: Understand the latest question
    standalone_question = contextualize_question(
        question=question,
        chat_history=chat_history,
        llm=llm,
    )

    # Step 2: Retrieve documents using contextualized question
    retrieved_documents = retrieve_documents(
        query=standalone_question,
        vector_store=vector_store,
    )

    # Step 3: Prepare retrieved context
    context = format_context(
        retrieved_documents
    )

    # Step 4: Generate answer using history and RAG context
    chain = (
        RAG_PROMPT
        | llm
        | StrOutputParser()
    )

    answer = chain.invoke(
        {
            "chat_history": chat_history or "No previous conversation.",
            "question": question,
            "context": context,
        }
    )

    # Step 5: Return answer and source information
    return {
        "answer": answer.strip(),
        "sources": extract_sources(retrieved_documents),
        "retrieved_count": len(retrieved_documents),
        "retrieval_question": standalone_question,
    }
