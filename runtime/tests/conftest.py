import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # tests never download
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

MODEL = os.environ.get("ENGRAM_TEST_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")

RECORDS = [
    "Record 1: Asha's account limit is 4200 rupees.",
    "Record 2: Ravi's account limit is 9100 rupees.",
    "Record 3: Meera works at the Pune office.",
    "Record 4: Kabir's employee number is 7731.",
    "Record 5: The Delhi warehouse closes at 9 pm.",
    "Record 6: Order 5512 was shipped on a Tuesday.",
    "Record 7: Farah's favourite colour is green.",
    "Record 8: The backup server is named falcon.",
]
# question, a string the right answer contains
QUESTIONS = [
    ("What is Asha's account limit? Answer with the number only.", "4200"),
    ("What is Ravi's account limit? Answer with the number only.", "9100"),
    ("Which office does Meera work at? Answer with the city only.", "Pune"),
    ("What is Kabir's employee number? Answer with the number only.", "7731"),
    ("When does the Delhi warehouse close? Answer with the time only.", "9"),
    ("On which day was order 5512 shipped? Answer with the day only.", "Tuesday"),
    ("What is Farah's favourite colour? Answer with one word.", "green"),
    ("What is the backup server named? Answer with one word.", "falcon"),
]


def _cached(name: str) -> bool:
    if os.path.isdir(name):
        return True
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(name, local_files_only=True)
        return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def engine():
    if not _cached(MODEL):
        pytest.skip(f"{MODEL} is not in the local Hugging Face cache")
    from engram_runtime.engine import Engine

    return Engine(MODEL)
