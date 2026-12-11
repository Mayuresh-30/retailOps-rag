
import logging

import gradio as gr
from langchain_groq import ChatGroq

from src.config import GROQ_API_KEY, LLM_MODEL
from src.ingestion.embeddings import create_embedding_model
from src.ingestion.vector_store import create_vector_store
from src.pipeline.rag_chain import answer_question
from src.ui.chat_history import format_chat_history


# --------------------------------------------------
# 1. APPLICATION CONFIGURATION
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)

APP_TITLE = "RetailOps Intelligence"

WELCOME_MESSAGE = """
Hello! Welcome to **RetailOps Intelligence**.

I'm your AI-powered retail knowledge assistant.

I can help you with:

- **Products:** Product details, specifications and pricing.
- **Returns:** Return and refund policies.
- **Shipping:** Delivery and shipping information.
- **Inventory:** Inventory operations and procedures.
- **Support:** Customer support guidelines.

How can I help you today?
"""

INITIAL_SOURCES_MESSAGE = (
    "Ask a question to see the knowledge base documents "
    "used to generate the answer."
)

ERROR_MESSAGE = (
    "I'm sorry, but I couldn't process your question right now. "
    "Please try again in a moment."
)


# --------------------------------------------------
# 2. INITIALIZE APPLICATION COMPONENTS
# --------------------------------------------------

def initialize_application():

    logger.info("Initializing %s...", APP_TITLE)

    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Check your .env configuration."
        )

    logger.info("Loading embedding model...")
    embeddings = create_embedding_model()

    logger.info("Connecting to ChromaDB...")
    vector_store = create_vector_store(
        embeddings=embeddings
    )

    logger.info("Initializing Groq LLM...")
    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=0,
        api_key=GROQ_API_KEY,
        reasoning_format="hidden",
    )

    logger.info("All components initialized successfully.")

    return vector_store, llm


vector_store, llm = initialize_application()


# --------------------------------------------------
# 4. FORMAT RETRIEVED SOURCES
# --------------------------------------------------

def format_sources(sources: list) -> str:

    if not sources:
        return "No source documents were retrieved."

    source_parts = []

    for index, source in enumerate(sources, start=1):

        source_parts.append(
            f"""
### Source {index}: `{source['source']}`

**Chunk:** {source['chunk_index']}

{source['content']}
"""
        )

    return "\n---\n".join(source_parts)


# --------------------------------------------------
# 5. HANDLE USER QUESTIONS
# --------------------------------------------------

def respond(message: str, history: list):

    history = history or []

    if not message or not message.strip():
        return "", history, "Please enter a question first."

    message = message.strip()

    chat_history = format_chat_history(
        history,
        welcome_message=WELCOME_MESSAGE,
    )

    try:

        logger.info("Processing a user question.")

        result = answer_question(
            question=message,
            vector_store=vector_store,
            chat_history=chat_history,
            llm=llm,
        )

        answer = result.get("answer")

        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("The RAG pipeline returned an empty answer.")

        updated_history = history + [
            {
                "role": "user",
                "content": message,
            },
            {
                "role": "assistant",
                "content": answer,
            },
        ]

        sources_markdown = format_sources(
            result.get("sources", [])
        )

        logger.info("Question processed successfully.")

        return "", updated_history, sources_markdown

    except Exception:

        logger.exception("Failed to process user question.")

        updated_history = history + [
            {
                "role": "user",
                "content": message,
            },
            {
                "role": "assistant",
                "content": ERROR_MESSAGE,
            },
        ]

        return "", updated_history, (
            "Sources are unavailable because the request failed."
        )


# --------------------------------------------------
# 6. CLEAR CONVERSATION
# --------------------------------------------------

def clear_chat():

    logger.info("Conversation cleared.")

    return (
        [{"role": "assistant", "content": WELCOME_MESSAGE}],
        "",
        INITIAL_SOURCES_MESSAGE,
    )


# --------------------------------------------------
# 7. BUILD GRADIO INTERFACE
# --------------------------------------------------

with gr.Blocks(
    title=APP_TITLE,
    
) as demo:

    gr.Markdown(
        """
        # <span style="color:#2563eb;">RetailOps</span> Intelligence

        Your intelligent assistant for retail knowledge and operations.

        <small>Product knowledge · Business policies · Inventory · Customer support</small>
        """
    )

    gr.Markdown("---")

    chatbot = gr.Chatbot(
        value=[
            {
                "role": "assistant",
                "content": WELCOME_MESSAGE,
            }
        ],
        height=480,
        placeholder="Start your conversation...",
        show_label=False,
        layout="bubble",
        buttons=["copy_all"],
    )

    with gr.Row():

        message_input = gr.Textbox(
            placeholder="Ask your retail-related question...",
            show_label=False,
            scale=8,
            lines=1,
            max_lines=4,
            autofocus=True,
        )

        send_button = gr.Button(
            "Send",
            variant="primary",
            scale=1,
        )

    with gr.Row():

        clear_button = gr.Button(
            "Clear conversation",
            variant="secondary",
            size="sm",
        )

    gr.Markdown("### Try asking")

    gr.Examples(
        examples=[
            "What is the price of Nova X5?",
            "Can I return my phone after 12 days?",
            "What is the shipping policy?",
            "How should we handle damaged inventory?",
            "Which products have a 12-month warranty?",
        ],
        inputs=message_input,
    )

    with gr.Accordion(
        "Retrieved source documents",
        open=False,
    ):

        sources_output = gr.Markdown(
            INITIAL_SOURCES_MESSAGE
        )

    
    
# Send button
    send_event = send_button.click(
        fn=respond,
        inputs=[message_input, chatbot],
        outputs=[
            message_input,
            chatbot,
            sources_output,
        ],
    )

    send_event.then(
        fn=None,
        js="""
            () => {
            const textbox = document.querySelector(
            'textarea[placeholder="Ask your retail-related question..."]'
            );
            if (textbox) textbox.focus();
            }
            """,
    )


# Enter key
    submit_event = message_input.submit(
        fn=respond,
        inputs=[message_input, chatbot],
        outputs=[
            message_input,
            chatbot,
            sources_output,
        ],
    )

    submit_event.then(
        fn=None,
        js="""
        () => {
        const textbox = document.querySelector(
            'textarea[placeholder="Ask your retail-related question..."]'
        );
        if (textbox) textbox.focus();
        }
        """,
    )


    # Clear conversation
    clear_button.click(
        fn=clear_chat,
        inputs=[],
        outputs=[
            chatbot,
            message_input,
            sources_output,
        ],
    )


# --------------------------------------------------
# 8. LAUNCH APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    demo.queue()

    demo.launch(
        theme=gr.themes.Soft(),
        share=False,
    )
