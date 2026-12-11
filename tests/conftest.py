from unittest.mock import patch

import dotenv


_dotenv_load_patch = patch.object(
    dotenv,
    "load_dotenv",
    return_value=False,
)
_dotenv_load_patch.start()
