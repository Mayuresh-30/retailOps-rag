import unittest

from src.ui.chat_history import format_chat_history


class FormatChatHistoryTests(unittest.TestCase):
    def test_formats_structured_gradio_text_blocks(self):
        history = [
            {
                "role": "user",
                "content": [{"type": "text", "text": "My name is Mayure."}],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Hi Mayure!"}],
            },
        ]

        self.assertEqual(
            format_chat_history(history),
            "User: My name is Mayure.\nAssistant: Hi Mayure!",
        )

    def test_formats_legacy_string_content(self):
        history = [
            {"role": "user", "content": "My name is Mayure."},
            {"role": "assistant", "content": "Hi Mayure!"},
        ]

        self.assertEqual(
            format_chat_history(history),
            "User: My name is Mayure.\nAssistant: Hi Mayure!",
        )

    def test_filters_welcome_message_after_text_extraction(self):
        history = [
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Welcome"}],
            },
            {
                "role": "user",
                "content": [{"type": "text", "text": "Hello"}],
            },
        ]

        self.assertEqual(
            format_chat_history(history, welcome_message="Welcome"),
            "User: Hello",
        )

    def test_ignores_non_text_content_blocks(self):
        history = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "ignored"},
                    {"type": "text", "text": "Can I return it?"},
                ],
            },
        ]

        self.assertEqual(
            format_chat_history(history),
            "User: Can I return it?",
        )

    def test_ignores_unsupported_roles(self):
        history = [
            {"role": "system", "content": "Do not include this."},
            {"role": "developer", "content": "Nor this."},
            {"role": "user", "content": "Keep this."},
        ]

        self.assertEqual(
            format_chat_history(history),
            "User: Keep this.",
        )

    def test_keeps_only_the_latest_twenty_messages(self):
        history = [
            {"role": "user", "content": f"Message {index}"}
            for index in range(21)
        ]

        result = format_chat_history(history)

        self.assertNotIn("Message 0", result)
        self.assertIn("Message 1", result)
        self.assertIn("Message 20", result)

    def test_preserves_user_name_and_assistant_reply(self):
        history = [
            {
                "role": "user",
                "content": [{"type": "text", "text": "My name is Mayure."}],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Hi Mayure!"}],
            },
        ]

        result = format_chat_history(history)

        self.assertIn("User: My name is Mayure.", result)
        self.assertIn("Assistant: Hi Mayure!", result)


if __name__ == "__main__":
    unittest.main()
