from cs329x.style import STYLE_FEATURES, style_features


def test_all_features_present():
    assert set(style_features("hello")) == set(STYLE_FEATURES)


def test_structure_counts():
    text = "## Tips\n\n**Step one:**\n- Save money\n- Spend less\n1. Budget\n2) Track"
    f = style_features(text)
    assert f["list_items"] == 4
    assert f["headers"] == 2


def test_rates_are_per_100_words():
    f = style_features("You might like it. " * 25)  # 100 words
    assert f["n_words"] == 100
    assert f["hedges_per100"] == 25
    assert f["you_per100"] == 25


def test_refusal_and_question():
    assert style_features("I can't help with that.")["refusal"] == 1.0
    assert style_features("I can help with that.")["refusal"] == 0.0
    assert style_features("Want more ideas?")["ends_with_question"] == 1.0


def test_empty_text():
    f = style_features("")
    assert f["n_words"] == 0 and f["hedges_per100"] == 0.0
