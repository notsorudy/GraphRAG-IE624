"""Run: python tests/test_resolution.py"""
from graphrag.graph import _guard


def test_same_entity_passes():
    assert _guard("Hubert Humphrey", "Hubert Horatio Humphrey Jr.")
    assert _guard("Edwin Sherin", "Ed Sherin")
    assert _guard("Viktor Abakumov", "Viktor Semyonovich Abakumov")
    assert _guard("Anthony Ashley-Cooper, 10th Earl of Shaftesbury", "Anthony Ashley Cooper, 10th Earl of Shaftesbury")


def test_family_members_blocked():
    assert not _guard("Anthony Ashley-Cooper, 10th Earl of Shaftesbury", "Anthony Ashley-Cooper, 1st Earl of Shaftesbury")
    assert not _guard("Margaret de Clare", "Eleanor de Clare")
    assert not _guard("Henry II of England", "Edward II of England")
    assert not _guard("Konrad III the Red", "Konrad II of Masovia")
    assert not _guard("Hubert Humphrey", "Skip Humphrey")
    assert not _guard("George Lyttelton, 1st Baron Lyttelton", "Thomas Lyttelton, 2nd Baron Lyttelton")


def test_short_and_part_of_blocked():
    assert not _guard("Isa", "Hamad bin Isa Al Khalifa")
    assert not _guard("Henry II", "Henry II of England")
    assert not _guard("Washington and Lee University", "Alumni Association of Washington and Lee University",
                      "ORGANIZATION")
    assert _guard("Buenos Aires", "Buenos Aires Province", "LOCATION")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
