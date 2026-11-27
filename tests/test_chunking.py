"""Run: python tests/test_chunking.py"""
from graphrag.chunking import chunk_document, count_tokens, split_sentences


def test_sentences():
    t = ('J. R. R. Tolkien was born in 1892. He moved to Oxford in 1911. Dr. Smith met him at '
         'St. Mary church, e.g. on Sundays. Later (in 1925) he became a professor! "Hobbits" came next.')
    got = split_sentences(t)
    assert got == [
        "J. R. R. Tolkien was born in 1892.",
        "He moved to Oxford in 1911.",
        "Dr. Smith met him at St. Mary church, e.g. on Sundays.",
        "Later (in 1925) he became a professor!",
        '"Hobbits" came next.',
    ], got


def test_short_doc_is_one_chunk_with_title():
    c = chunk_document({"doc_id": "d1", "title": "Skip Humphrey", "text": "He was born in 1942."})
    assert len(c) == 1 and c[0]["text"] == "Skip Humphrey\nHe was born in 1942." and c[0]["chunk_id"] == "d1#0"


def test_long_doc_split_with_overlap_and_budget():
    body = " ".join(f"Sentence number {i} talks about topic {i} in some detail." for i in range(200))
    c = chunk_document({"doc_id": "d2", "title": "Long", "text": body}, max_tokens=100, overlap=1)
    assert len(c) > 1
    assert all(x["n_tokens"] <= 100 for x in c)
    assert all(x["text"].startswith("Long\n") for x in c)
    last_sent = c[0]["text"].split(". ")[-1]
    assert c[1]["text"].split("\n", 1)[1].startswith(last_sent.rstrip(".")), "overlap sentence missing"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
