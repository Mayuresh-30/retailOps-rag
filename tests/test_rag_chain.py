import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from src.pipeline import rag_chain
from src.ui.chat_history import format_chat_history


def make_llm(
    responses: list[str],
    prompts: list[str],
) -> RunnableLambda:
    response_iter = iter(responses)

    def respond(prompt_value: object) -> str:
        messages = prompt_value.to_messages()
        prompts.append("\n".join(str(message.content) for message in messages))
        return next(response_iter)

    return RunnableLambda(respond)


def test_blank_question_is_rejected_before_llm_or_retrieval() -> None:
    with pytest.raises(ValueError, match="Question cannot be empty"):
        rag_chain.answer_question(" \n ", vector_store=object())


def test_empty_history_skips_contextualization_and_retrieves_original_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts: list[str] = []
    retrieved_queries: list[str] = []
    llm = make_llm(["A generic answer."], prompts)

    def retrieve(query: str, vector_store: object) -> list:
        retrieved_queries.append(query)
        return []

    monkeypatch.setattr(rag_chain, "retrieve_documents", retrieve)

    result = rag_chain.answer_question(
        "  What is my name?  ",
        vector_store=object(),
        llm=llm,
    )

    assert retrieved_queries == ["What is my name?"]
    assert len(prompts) == 1
    assert result["retrieval_question"] == "What is my name?"
    assert result["retrieved_count"] == 0
    assert result["sources"] == []


def test_contextualized_retrieval_keeps_original_question_and_history_in_final_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = format_chat_history(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "My name is Mayure."}
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Nice to meet you, Mayure!"}
                ],
            },
        ]
    )
    contextualized_query = "What name did the user provide?"
    document = Document(
        page_content="Returns are accepted within 30 days.",
        metadata={"source": "policies/returns.md", "chunk_index": 2},
    )
    retrieved_queries: list[str] = []

    def retrieve(query: str, vector_store: object) -> list:
        retrieved_queries.append(query)
        return [(document, 0.2)]

    monkeypatch.setattr(rag_chain, "retrieve_documents", retrieve)
    prompts: list[str] = []
    llm = make_llm(
        [contextualized_query, "Your name is Mayure."],
        prompts,
    )

    result = rag_chain.answer_question(
        "What is my name?",
        vector_store=object(),
        chat_history=history,
        llm=llm,
    )

    assert len(prompts) == 2
    assert "My name is Mayure." in prompts[0]
    assert "What is my name?" in prompts[0]
    assert retrieved_queries == [contextualized_query]

    final_prompt = prompts[1]
    assert f"Conversation history:\n{history}" in final_prompt
    assert "Original user question:\nWhat is my name?" in final_prompt
    assert (
        "Retrieved knowledge base context:\n<context>"
        in final_prompt
    )
    assert "Source: policies/returns.md" in final_prompt
    assert "Returns are accepted within 30 days." in final_prompt
    assert result == {
        "answer": "Your name is Mayure.",
        "sources": [
            {
                "source": "policies/returns.md",
                "chunk_index": 2,
                "content": "Returns are accepted within 30 days.",
            }
        ],
        "retrieved_count": 1,
        "retrieval_question": contextualized_query,
    }
