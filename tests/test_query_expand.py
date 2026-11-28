"""Query expansion and level inference helpers."""

from src.query_expand import expand_query, infer_level_hint, lexical_terms


def test_expand_thesis_query():
    variants = expand_query("What's the difference between thesis and non-thesis master's?")
    assert variants[0].startswith("What's the difference")
    joined = " ".join(variants).lower()
    assert "thesis option" in joined or "non-thesis" in joined
    assert len(variants) >= 2


def test_expand_probation_query():
    variants = expand_query("academic probation GPA requirements")
    assert any("probation" in v.lower() for v in variants)
    assert len(variants) >= 2


def test_infer_level_hint():
    assert infer_level_hint("thesis vs non-thesis master's") == "graduate"
    assert infer_level_hint("undergraduate academic probation") == "undergraduate"
    assert infer_level_hint("what is the refund policy?") is None
    assert infer_level_hint("Computer Science MS credit hours") == "graduate"
    assert infer_level_hint("i am a masters student") == "graduate"


def test_expand_computer_science_ms_query():
    variants = expand_query("What are the credit hours for the Computer Science MS?")
    joined = " ".join(variants).lower()
    assert "computer science" in joined
    assert "53-976" in joined or "30 hours" in joined or "master of science" in joined
    assert len(variants) >= 2


def test_lexical_terms_include_non_thesis():
    terms = lexical_terms("thesis vs non-thesis master's options")
    assert "non-thesis" in terms or "thesis" in terms
    cs_terms = lexical_terms("computer science master's hours")
    assert "computer science" in cs_terms


def test_graduate_as_verb_is_not_a_graduate_level_hint():
    # Regression: "graduate summa cum laude" was routed to the Graduate Catalog.
    assert infer_level_hint("What GPA do I need to graduate summa cum laude?") is None
    assert infer_level_hint("When can I graduate?") is None
    assert infer_level_hint("I will graduate in May") is None


def test_graduate_as_noun_is_a_graduate_level_hint():
    assert infer_level_hint("graduate student full-time hours") == "graduate"
    assert infer_level_hint("I am a graduate student") == "graduate"
    assert infer_level_hint("graduate assistantship positions") == "graduate"
    assert infer_level_hint("as a grad student can I work on campus") == "graduate"


def test_time_limit_expansion_targets_degree_completion_only():
    def has_time_rule(q):
        return any("Time Limitation" in v for v in expand_query(q))

    assert has_time_rule("Is there a time limit for completing my master's degree?")
    assert has_time_rule("How long do I have to finish my master's degree?")
    assert not has_time_rule("How long do I have to appeal a final grade?")
