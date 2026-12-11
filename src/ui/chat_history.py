"""Utilities for converting Gradio chat messages to prompt history."""


def format_chat_history(
    history: list | None,
    welcome_message: str = "",
) -> str:
    """Format recent Gradio messages as plain-text conversation history.

    Gradio 6 may represent message content as a list of typed content
    blocks, while older or locally constructed messages may contain a
    plain string. Non-text blocks are ignored.
    """
    history_parts = []

    # Keep the latest 20 messages (10 conversation turns).
    for message in (history or [])[-20:]:
        if not isinstance(message, dict):
            continue

        role = message.get("role", "user")
        content = message.get("content", "")

        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            text = "\n".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            )
        elif isinstance(content, dict) and content.get("type") == "text":
            text = content.get("text", "")
        else:
            continue

        if not text.strip() or text.strip() == welcome_message.strip():
            continue

        if role in ("user", "assistant"):
            history_parts.append(f"{role.capitalize()}: {text}")

    return "\n".join(history_parts)
