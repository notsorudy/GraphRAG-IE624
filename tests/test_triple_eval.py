"""Run: python tests/test_triple_eval.py"""
from graphrag.triple_eval import dates_match, names_match, parse_date, score


def test_dates():
    assert dates_match(parse_date("18 February 1923"), parse_date("1923-02-18"))
    assert dates_match(parse_date("January 15, 1930"), parse_date("1930-01-15"))
    assert dates_match(parse_date("1930"), parse_date("1930-01-15"))      # year-only is compatible
    assert not dates_match(parse_date("1931-01-15"), parse_date("1930-01-15"))


def test_names():
    assert names_match("Polish-Russian War (film)", "Polish-Russian War")
    assert names_match("Hubert Humphrey", "Hubert Horatio Humphrey")
    assert names_match("Zdenek Podskalsky", "Zdeněk Podskalský")
    assert not names_match("Hubert Humphrey", "Skip Humphrey")
    assert not names_match("Konrad III the Red", "Konrad III Rudy")        # alias: resolution's job


def test_score():
    ext = {"c1": {"entities": [{"name": "Edwin Sherin", "attributes": {"date_of_birth": "1930-01-15"}},
                               {"name": "Valdez Is Coming", "attributes": {}}],
                  "relations": [{"source": "Edwin Sherin", "target": "Valdez Is Coming", "label": "directed"}]}}
    gold = [["Valdez Is Coming", "director", "Edwin Sherin"],
            ["Edwin Sherin", "date of birth", "January 15, 1930"],
            ["Edwin Sherin", "spouse", "Jane Alexander"]]
    s = score(ext, gold)
    assert s["n_found"] == 2 and s["missed"] == [("Edwin Sherin", "spouse", "Jane Alexander")], s


def test_aliases_and_demonyms():
    ext = {"c1": {"entities": [
        {"name": "Claudia Livia Julia", "aliases": ["Livilla"], "attributes": {}},
        {"name": "Antonia Minor", "attributes": {}},
        {"name": "Julien Guerrier", "attributes": {}}, {"name": "France", "attributes": {}},
        {"name": "Marc Pajot", "attributes": {"nationality": "French"}}],
        "relations": [{"source": "Claudia Livia Julia", "target": "Antonia Minor", "label": "daughter_of"},
                      {"source": "Julien Guerrier", "target": "France", "label": "has_nationality"}]}}
    gold = [["Livilla", "mother", "Antonia Minor"], ["Julien Guerrier", "country of citizenship", "French"],
            ["Marc Pajot", "country of citizenship", "France"]]
    assert score(ext, gold)["n_found"] == 3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
