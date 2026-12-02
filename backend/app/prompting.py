"""The prompt both pipelines send.

It lives in one place so the only thing that can differ between the two requests
is the retrieved context.
"""

from __future__ import annotations

from typing import Dict, List

ANSWER_SYSTEM_PROMPT = (
    "You are an enterprise knowledge assistant for Helios Aerospace. "
    "Answer strictly from the supplied context. "
    "If the context does not contain enough information to answer fully, say "
    "exactly which part is missing. Never invent identifiers, names or figures. "
    "Cite the source document ids you relied on in square brackets."
)

ANSWER_INSTRUCTION = (
    "Answer using only the context above. When the answer follows a chain "
    "of relationships, state the chain explicitly."
)


def answer_messages(context: str, question: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Context:\n\n{context}\n\n"
                f"Question: {question}\n\n"
                f"{ANSWER_INSTRUCTION}"
            ),
        },
    ]
