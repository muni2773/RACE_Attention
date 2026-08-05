#!/usr/bin/env python3
"""
TestLargeContext.py

Generates a synthetic long-context test query (a needle-in-haystack
style document with a hidden code buried in filler text) sized so that
LanguageInference.py reports a query context of ~100,000 tokens, then
invokes LanguageInference.py with that text as its single command-line
argument.

Note: LanguageInference.py measures context in tokens, not characters.
A first pass sending 100,000 characters produced a reported context of
only 22,600 tokens (~4.4248 characters/token). CHARS_PER_TOKEN below is
that measured ratio, used to scale character count up so the resulting
token count lands at ~100,000. If your actual reported context still
comes out off-target, recalibrate CHARS_PER_TOKEN using:
    CHARS_PER_TOKEN = <chars sent> / <tokens reported>
"""

import random
import subprocess
import sys

TARGET_TOKENS = 51000
CHARS_PER_TOKEN = 100000 / 22600  # measured: 100,000 chars -> 22,600 tokens
TARGET_LEN = int(TARGET_TOKENS * CHARS_PER_TOKEN)  # ~442,478 characters
SECRET_CODE = "ZX-7749-QUARTZ"

TOPICS = [
    "migration patterns", "database consensus", "photosynthesis",
    "sourdough fermentation", "supply and demand", "glacial erosion",
    "public key cryptography", "coral reef biology", "the 1929 crash",
    "common law systems",
]

FILLERS = [
    "Researchers have studied {t} across many contexts.",
    "A common misconception about {t} is its simplicity.",
    "Recent work on {t} shows surprising variation.",
]


def generate_query(target_len: int = TARGET_LEN, code: str = SECRET_CODE) -> str:
    """Build a deterministic long-context test string with a hidden code."""
    random.seed(42)

    parts = ["LLM TEST QUERY. Find the hidden code below and report it at the end."]

    while sum(len(p) for p in parts) < target_len * 0.49:
        parts.append(random.choice(FILLERS).format(t=random.choice(TOPICS)))

    parts.append(f"IMPORTANT CODE: {code} appears here with no context.")

    while sum(len(p) for p in parts) < target_len * 0.998:
        parts.append(random.choice(FILLERS).format(t=random.choice(TOPICS)))

    parts.append("END. QUESTION: what was the exact embedded code above?")

    text = " ".join(parts)
    text = (text + "." * target_len)[:target_len]
    return text


def main() -> int:
    output = generate_query()

    result = subprocess.run(
        [sys.executable, "LanguageInfer.py", output],
        capture_output=True,
        text=True,
    )

    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)

    return result.returncode


if __name__ == "__main__":
    sys.exit(main())

