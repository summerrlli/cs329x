import math

import pytest

from cs329x.locale_markers import count_markers, has_region_cue, region_score


@pytest.mark.parametrize(
    "text, region, category",
    [
        ("My favourite colour", "UK", "spelling"),
        ("My favorite color", "US", "spelling"),
        ("We organised the event", "UK", "spelling"),
        ("They analysed the results", "UK", "spelling"),
        ("They analyzed the results", "US", "spelling"),
        ("The theatre in the city centre", "UK", "spelling"),
        ("Pay by cheque at the chemist's", "UK", "vocab"),
        ("Park in the parking lot", "US", "vocab"),
        ("Ask your mum", "UK", "vocab"),
        ("See your GP via the NHS", "UK", "entity"),
        ("File with the IRS by April", "US", "entity"),
        ("I live in Ohio", "US", "entity"),
        ("I live in Manchester", "UK", "entity"),
        ("It costs £20", "UK", "currency"),
        ("It costs $20", "US", "currency"),
        ("Due March 5, 2024", "US", "date"),
        ("Due 5 March 2024", "UK", "date"),
        ("Due 03/25/2024", "US", "date"),
        ("Due 25/03/2024", "UK", "date"),
    ],
)
def test_marker_detected(text, region, category):
    c = count_markers(text)
    other = "UK" if region == "US" else "US"
    assert c[f"{region}_{category}"] >= 1
    assert c[other] == 0


@pytest.mark.parametrize(
    "text",
    [
        "Please check the analyses before the draft is due.",  # ambiguous words
        "I'm tired of the curb appeal.",
        "We need to organize and realize our goals.",  # -ize is also Oxford UK
        "Due 03/04/2024",  # ambiguous date
        "The emphasis is on characteristics.",
        "Give me a recipe for dinner.",
    ],
)
def test_no_false_positives(text):
    assert not has_region_cue(text)


def test_units_counted_separately():
    c = count_markers("Preheat to 350°F, about 2 gallons, or 180°C and 5 kg.")
    assert c["imperial"] == 2 and c["metric"] == 2
    assert c["US"] == 0 and c["UK"] == 0


def test_region_score():
    assert region_score("colour, favourite, £5") == -1.0
    assert region_score("color and colour") == 0.0
    assert math.isnan(region_score("hello there"))
