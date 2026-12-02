"""Chunk overlap is made of whole words.

The overlap carried between pieces of a long paragraph used to be the last N
characters, which starts most chunks with the tail of a word.
"""

from __future__ import annotations

import unicodedata
from itertools import pairwise

import pytest

from app.basic_rag.pipeline import chunk_document
from app.dataset.corpus import Document

PUNCTUATION = (
    'The valve (type CVA-12) failed; "retest" was ordered... Was it logged? '
    "Yes! The report, however, is incomplete: see item 4.2, page 7. "
) * 6
LONG_WORDS = (
    "Short start. Then pneumonoultramicroscopicsilicovolcanoconiosis appears. "
    "See https://example.com/a/very/long/path/without/any/spaces?query=value. End. "
) * 5
UNICODE = (
    "L’équipe a vérifié la pièce défectueuse à Genève. "
    + unicodedata.normalize("NFD", "Éléonore répète l'opération très soigneusement. ")
    + "اختبر الفريق الصمام قبل التسليم. "
    "The crew 👩‍🚀 signed off 🇫🇷 today. "
    "Prix : 12 500 EUR par unité. "
) * 5
TEXTS = {"punctuation": PUNCTUATION, "long words": LONG_WORDS, "unicode": UNICODE}


def chunks_of(text: str, size: int, overlap: int):
    document = Document(doc_id="d", title="d", path="d.md", text=text)
    return [chunk.text for chunk in chunk_document(document, size, overlap)]


def shared_edge(previous: str, following: str) -> str:
    """The longest run ending ``previous`` that also starts ``following``."""
    for length in range(min(len(previous), len(following)), 0, -1):
        if previous.endswith(following[:length]):
            return following[:length]
    return ""


@pytest.mark.parametrize("overlap", [0, 1, 7, 20, 45])
@pytest.mark.parametrize("size", [60, 90, 200])
@pytest.mark.parametrize("name", TEXTS)
def test_every_chunk_is_made_of_whole_words(name, size, overlap):
    text = TEXTS[name]

    chunks = chunks_of(text, size, overlap)

    produced = [word for chunk in chunks for word in chunk.split()]
    assert set(produced) == set(text.split())
    assert len(produced) >= len(text.split())


@pytest.mark.parametrize("overlap", [0, 7, 20, 45])
@pytest.mark.parametrize("size", [60, 90, 200])
def test_nothing_is_lost_or_reordered(size, overlap):
    # Every word is unique, so overlap cannot stand in for a missing piece.
    text = " ".join(f"Item{n} holds{n} part{n}, lot{n}." for n in range(60))

    chunks = chunks_of(text, size, overlap)

    produced = [word for chunk in chunks for word in chunk.split()]
    assert list(dict.fromkeys(produced)) == text.split()


@pytest.mark.parametrize("overlap", [12, 25, 40])
@pytest.mark.parametrize("name", TEXTS)
def test_overlap_is_the_whole_words_ending_the_previous_chunk(name, overlap):
    chunks = chunks_of(TEXTS[name], 90, overlap)
    assert len(chunks) > 1

    for previous, following in pairwise(chunks):
        words = previous.split()
        # The expected carry: as many trailing words as fit in the budget.
        expected = []
        while words and len(" ".join([words[-1], *expected])) <= overlap:
            expected.insert(0, words.pop())
        assert following.split()[: len(expected)] == expected


def test_word_longer_than_the_overlap_is_not_carried_in_part():
    text = "Alpha beta supercalifragilisticexpialidocious. " * 6

    chunks = chunks_of(text, 60, 10)

    assert all(chunk.startswith("Alpha") for chunk in chunks)


def test_word_longer_than_the_chunk_size_stays_whole():
    word = "x" * 150
    text = f"Begin here. {word}. Finish now. " * 3

    chunks = chunks_of(text, 50, 20)

    assert sum(chunk.split().count(word + ".") for chunk in chunks) >= 3
    assert all(w in {"Begin", "here.", word + ".", "Finish", "now."}
               for chunk in chunks for w in chunk.split())


def test_zero_overlap_repeats_nothing():
    chunks = chunks_of(PUNCTUATION, 90, 0)

    assert " ".join(chunks).split() == PUNCTUATION.split()


def test_overlap_text_matches_the_previous_chunk_exactly():
    chunks = chunks_of(PUNCTUATION, 120, 30)

    for previous, following in pairwise(chunks):
        edge = shared_edge(previous, following)
        assert 0 < len(edge) <= 30
        assert following[len(edge)] == " "


# ----------------------------------------------------------------------
# Paragraph boundaries
# ----------------------------------------------------------------------
def test_short_paragraphs_are_never_split_and_overlap_whole():
    paragraphs = [f"Paragraph {n} has a few plain words." for n in range(8)]

    chunks = chunks_of("\n\n".join(paragraphs), 90, 40)

    pieces = [piece for chunk in chunks for piece in chunk.split("\n\n")]
    assert set(pieces) == set(paragraphs)
    for previous, following in pairwise(chunks):
        assert following.split("\n\n")[0] == previous.split("\n\n")[-1]


@pytest.mark.parametrize("overlap", [0, 10, 35])
def test_long_paragraph_between_short_ones_keeps_words_whole(overlap):
    text = "\n\n".join(["Opening note.", PUNCTUATION.strip(), "Closing note."])

    chunks = chunks_of(text, 80, overlap)

    assert chunks[0] == "Opening note."
    assert chunks[-1] == "Closing note."
    assert {w for chunk in chunks for w in chunk.split()} == set(text.split())
