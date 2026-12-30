"""Offline tests for examples/complexity_measures and the scorer it uses from
skills/deslopping-text/scripts, on real spaCy parses and a stub decider.

They pin the object-relative and noun-compound rules, the paper's dependency-length bins and
the comparison against a human baseline. Skipped when spaCy or `en_core_web_sm` is missing.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

spacy = pytest.importorskip("spacy")
np = pytest.importorskip("numpy")

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "skills" / "deslopping-text" / "scripts")
)

import measure as m  # noqa: E402
import ngrams as ng  # noqa: E402


@pytest.fixture(scope="module")
def nlp() -> Any:
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        pytest.skip("en_core_web_sm is not installed")


class StubDecider:
    """Answers every question with `score` and records each request. `judge` is the server
    client's."""

    judge = m.HttpDecider.judge
    concurrency = 1

    def __init__(self, model: str = m.E4B, score: float = 1.0) -> None:
        self.model, self.score = model, score
        self.requests: list[tuple[str, list[dict[str, Any]]]] = []

    def ask(self, state: str, questions: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
        self.requests.append((state, list(questions.values())))
        return {key: {"type": "noul", "noul": self.score} for key in questions}


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        ("The woman who read the book left.", None),
        ("The dog that chased the cat barked.", None),
        ("The book which was written by her sold well.", None),
        ("The book that she read was long.", "with"),
        ("Interventions return typed actions that the framework interprets.", "with"),  # IN tag
        ("Handlers return typed decisions that the framework applies with care.", "with"),  # mark
        ("The man whom I met was kind.", "with"),
        ("She sold the house the contractors built.", "without"),
        ("This is the bug the test missed.", "without"),
        ("The day we arrived was cold.", None),
        ("The following year she collided with a cruiser.", None),
        ("By the time the crews passed, they were level.", None),
        ("It is not half the song it is live.", None),
        ("He wanted the advice Nero gave.", "without"),
        ("The place where she lives is quiet.", None),
        ("The person to whom I spoke agreed.", None),
        ("The man whose car I fixed paid me.", None),
    ],
)
def test_object_relative(nlp: Any, sentence: str, expected: str | None) -> None:
    (clause,) = [t for t in nlp(sentence) if t.dep_ == "relcl"]
    assert m.object_relative(clause) == expected


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        ("The cache eviction policy failed.", True),
        ("The power pop song charted.", True),
        ("The cache policy failed.", False),
        ("He moved to New York City.", False),
        ("The reader-patience budget ran out.", True),
        ("Hooks are low-level event callbacks.", False),  # "low-level" acts as an adjective
        ("They conflict with last-write-wins semantics.", False),
    ],
)
def test_stacked_compound_counts_common_nouns(nlp: Any, sentence: str, expected: bool) -> None:
    assert any(m.is_stacked_compound_head(t) for t in nlp(sentence)) is expected


def test_dependency_length_bins_skip_punctuation(nlp: Any) -> None:
    (sent,) = nlp("The old dog slept, and the cat watched.").sents
    index, total, arcs = m.dep_length_bin(sent)
    assert index == 1  # 8 words: the 6-10 bin
    assert arcs == 7  # every word but the root; punctuation arcs left out
    assert total > 0


def test_long_sentences_are_left_out_of_dependency_length(nlp: Any) -> None:
    (sent,) = nlp(" ".join(["word"] * 31) + ".").sents
    assert m.dep_length_bin(sent) is None


def test_standardized_dependency_length_renormalizes_missing_bins() -> None:
    counts = m.Counts()
    counts.dep_bin_lengths = [0, 20, 0, 0, 30]
    counts.dep_bin_arcs = [0, 10, 0, 0, 10]
    # Bin means 2.0 and 3.0, weights 0.25 and 0.25 renormalized to halves.
    assert m.standardized_dependency_length(counts, [0.5, 0.25, 0.0, 0.0, 0.25]) == 2.5


def test_measure_asks_one_request_per_sentence(nlp: Any) -> None:
    decider = StubDecider()
    counts = m.measure(nlp("The function swallows the error. It returns."), decider)
    assert len(decider.requests) == 2
    assert all(
        any("noun being used as a verb" in q["instructions"] for q in questions)
        for _, questions in decider.requests
    )
    assert counts.denominal_verbs == 2
    assert counts.inanimate_animate_pairs is not None


def test_e2b_uses_its_own_cutoff_and_leaves_the_inanimate_check_out(nlp: Any) -> None:
    text = "The function swallows the error. It returns."
    e2b = m.measure(nlp(text), StubDecider(m.E2B, score=0.3))
    assert e2b.denominal_verbs == 2  # 0.3 clears E2B's cutoff of 0.2
    assert e2b.inanimate_animate_pairs is None
    assert e2b.decider_model == m.E2B
    e4b = m.measure(nlp(text), StubDecider(m.E4B, score=0.3))
    assert e4b.denominal_verbs == 0  # but not E4B's 0.5
    assert e4b.inanimate_animate_pairs == 0


def test_report_compares_decider_rates_only_with_the_same_model(nlp: Any) -> None:
    baseline = _baseline()
    baseline["corpus"]["decider_model"] = m.E4B
    baseline["features"]["denominal_verbs_per_1k_sentences"] = {"values": [0.0, 100.0]}
    counts = m.measure(nlp("The function swallows the error."), StubDecider(m.E2B))
    assert "denominal_verbs_per_1k_sentences" not in m.report(counts, baseline)["human_comparison"]
    counts = m.measure(nlp("The function swallows the error."), StubDecider(m.E4B))
    assert "denominal_verbs_per_1k_sentences" in m.report(counts, baseline)["human_comparison"]


def test_review_pr_asks_only_about_verbs_in_the_noun_lemma_prefilter(nlp: Any) -> None:
    import review_pr as r

    batch = r.Batch(nlp, frozenset({"cache"}))
    job = batch.add("They cache the result and read the log.")
    decider = StubDecider(m.E2B)
    batch.run(decider)
    assert [len(questions) for _, questions in decider.requests] == [1]  # "cache", not "read"
    assert batch.jobs[job][0].denominal_verbs == 1


def test_denominal_candidates_follow_the_noun_lemma_prefilter(nlp: Any) -> None:
    (sent,) = nlp("They cache the result and read the log.").sents
    assert [t.text for t in m.denominal_candidates(sent, frozenset({"cache"}))] == ["cache"]
    assert len(m.denominal_candidates(sent, None)) == 2


@pytest.mark.parametrize(
    "sentence",
    ["The file was deleted.", "She wrote the report.", "John Smith wrote the report."],
)
def test_inanimate_candidates_skip_passives_and_people(nlp: Any, sentence: str) -> None:
    (sent,) = nlp(sentence).sents
    assert m.inanimate_candidates(sent) == []


def test_inanimate_candidates_include_pronouns_and_code(nlp: Any) -> None:
    doc = m.parse(nlp, "It bites. `load_model` swallows the error.")
    subjects = [s.text for sent in doc.sents for _, s in m.inanimate_candidates(sent)]
    assert subjects == ["It", "code"]


def test_inanimate_candidates_include_common_nouns(nlp: Any) -> None:
    (sent,) = nlp("The function swallows the error.").sents
    assert [(v.text, s.text) for v, s in m.inanimate_candidates(sent)] == [("swallows", "function")]


def test_inline_code_placeholders_are_not_words(nlp: Any) -> None:
    text, starts = m.strip_inline_code("Call `load_model` before `run`.")
    assert text == "Call code before code."
    assert [text[s : s + 4] for s in starts] == ["code", "code"]
    with_code = m.measure(m.parse(nlp, "Call `load_model` before `run`."), None)
    plain = m.measure(m.parse(nlp, "Call code before code."), None)
    assert with_code.rate_words == plain.rate_words - 2


def test_prepare_drops_markup_a_reader_does_not_see() -> None:
    text = (
        "---\ntitle: Setup\n---\n"
        "Read [the guide](https://x.dev/guide) first.<br>\n\n"
        "![diagram](d.png)\n\n"
        "| a | b |\n|---|---|\n\n"
        "[guide]: https://x.dev/guide\n\n"
        "<pre>raw code</pre>\n\n"
        "> ```py\n> x = 1\n> ```\n"
    )
    assert m.prepare(text).split() == ["Read", "the", "guide", "first."]


def test_docs_corpus_clean_keeps_the_text_a_reader_sees() -> None:
    from examples.complexity_measures import docs_corpus as d

    page = (
        "+++\ntitle = 'Pods'\n+++\n"
        "## Pods {#pods}\n\n"
        'A {{< glossary_tooltip text="Pod" term_id="pod" >}} runs {{< param "version" >}}.\n'
        "{{< note >}}\n"
        "!!! tip\n"
        "Set {{ site.name }} and use `{x}` here{: .note}.\n\n"
        "\tcode := 1\n"
    )
    assert m.prepare(d.clean(page)).split() == (
        "Pods A Pod runs code. Set code and use code here.".split()
    )
    esm = "import X from 'y'\n\nText."
    assert d.clean(esm, mdx=True).split() == ["Text."]
    assert d.clean(esm).split()[0] == "import"  # a markdown line that starts with "import"


def test_baseline_reads_folders_and_builds_a_reference_from_them(tmp_path: Path) -> None:
    from examples.complexity_measures import baseline as b

    (tmp_path / "docs" / "sub").mkdir(parents=True)
    (tmp_path / "docs" / "a.md").write_text("The cat sat on the mat.")
    (tmp_path / "docs" / "sub" / "b.txt").write_text("Use `x` to start.")
    (tmp_path / "docs" / "c.png").write_bytes(b"")
    files = b.document_files([tmp_path / "docs"])
    assert [f.name for f in files] == ["a.md", "b.txt"]
    model = b.build_ngrams_from(files, tmp_path / "ref.npz", "toy docs")
    assert model.info == {"source": "toy docs", "documents": 2, "words": 10}
    assert ng.NgramModel.load(tmp_path / "ref.npz").info == model.info


def test_measure_without_decider_leaves_hybrid_features_out(nlp: Any) -> None:
    counts = m.measure(nlp("The function swallows the error."), None)
    assert counts.denominal_verbs is None
    report = m.report(counts, _baseline())
    assert report["rates"]["denominal_verbs_per_1k_sentences"] is None
    assert "denominal_verbs_per_1k_sentences" not in report["human_comparison"]
    assert report["short_document"] is True


@pytest.fixture(scope="module")
def md_nlp() -> Any:
    """The pipeline `measure.py` runs: `en_core_web_sm` with `markdown_paragraphs`."""
    try:
        return m.load_nlp("en_core_web_sm")
    except SystemExit:
        pytest.skip("en_core_web_sm is not installed")


PAGE = (
    "# Setup\n\n"
    "The cache that the loader fills is read-only. Run `make` first.\n\n"
    "- The build step writes the page cache drop file.\n"
    "- Done.\n\n"
    "```sh\nmake\n```\n\n"
    "The service, which the team, when it starts, configures from the disk the build wrote, "
    "reads the settings that the operator, after the upgrade that the vendor shipped, changed.\n"
)


def test_paragraphs_are_the_markdown_blocks_and_add_up_to_the_page(md_nlp: Any) -> None:
    doc = m.parse(md_nlp, PAGE)
    found = m.paragraphs(doc)
    assert [" ".join(p.text.split()) for p in found] == [
        "Setup",
        "The cache that the loader fills is read-only. Run code first.",
        "The build step writes the page cache drop file.",
        "Done.",
        "The service, which the team, when it starts, configures from the disk the build wrote, "
        "reads the settings that the operator, after the upgrade that the vendor shipped, changed.",
    ]
    whole, parts = m.measure(doc, None), [m.measure_paragraph(doc, p) for p in found]
    assert [f for c in parts for f in c.flags] == whole.flags
    for name in ("words", "rare_word_tokens", "long_dep_tokens", "object_relative_clauses"):
        assert sum(getattr(c, name) for c in parts) == getattr(whole, name), name


def test_format_paragraphs_puts_the_most_reading_load_first(md_nlp: Any) -> None:
    lines = m.format_paragraphs(m.parse(md_nlp, PAGE)).splitlines()
    assert lines[0] == "--- paragraphs with flags, most reading load first (3 of 5) ---"
    heads = [i for i, line in enumerate(lines) if line.startswith("[")]
    assert [lines[i + 1].split(",")[0] for i in heads] == [
        "The service",
        "The build step writes the page cache drop file.",
        "The cache that the loader fills is read-only. Run code first.",
    ]
    assert lines[heads[1]].startswith("[2] 9 words, load ")
    assert lines[heads[1] + 2].startswith('  - "The build step writes the page cache drop …": ')


def _baseline() -> dict[str, Any]:
    return {
        "corpus": {"name": "test"},
        "dependency_length_bin_weights": [0.2] * 5,
        "features": {
            "stacked_noun_compounds_per_1k_words": {"values": [0.0, 1.0, 2.0, 3.0]},
            "object_relatives_with_relativizer_per_1k_words": {"values": [0.0, 1.0, 2.0, 3.0]},
        },
    }


def test_relative_difficulty_counts_relativized_object_relatives_as_harder() -> None:
    # Every rate is harder the higher it goes, object relatives with "that" included.
    result = m.compare(
        {
            "stacked_noun_compounds_per_1k_words": 3.0,
            "object_relatives_with_relativizer_per_1k_words": 3.0,
        },
        _baseline(),
    )
    stacked = result["features"]["stacked_noun_compounds_per_1k_words"]
    relativizer = result["features"]["object_relatives_with_relativizer_per_1k_words"]
    assert stacked["percentile"] == 87.5  # 3 below, 1 tied counted as half, of 4
    assert relativizer["rank_z"] == stacked["rank_z"] > 0
    assert result["relative_difficulty"] == pytest.approx(stacked["rank_z"])


def test_rank_z_bounds_zero_heavy_features() -> None:
    baseline = _baseline()
    baseline["features"] = {"denominal_verbs_per_1k_sentences": {"values": [0.0] * 9 + [5.0]}}
    far = m.compare({"denominal_verbs_per_1k_sentences": 40.0}, baseline)["features"]
    zero = m.compare({"denominal_verbs_per_1k_sentences": 0.0}, baseline)["features"]
    far, zero = far["denominal_verbs_per_1k_sentences"], zero["denominal_verbs_per_1k_sentences"]
    assert far["z"] > 20
    assert far["rank_z"] < 2
    assert zero["percentile"] == 45.0  # ties with nine zeros count as half, not "90th"


def test_compare_leaves_word_surprisal_out_of_relative_difficulty() -> None:
    baseline = _baseline()
    baseline["features"] = {
        "mean_word_surprisal": {"values": [3.0, 3.5]},
        "unattested_pairs_per_1k_pairs": {"values": [100.0, 200.0]},
    }
    result = m.compare(
        {"mean_word_surprisal": 9.0, "unattested_pairs_per_1k_pairs": 300.0}, baseline
    )
    assert list(result["features"]) == ["unattested_pairs_per_1k_pairs"]


def _toy_ngrams() -> Any:
    texts = [
        "The cat sat on the mat. The dog sat on the log.",
        "A cat saw the dog. The dog saw a cat on the mat.",
    ]
    return ng.NgramModel.build(ng.corpus_sentences(texts), info={"source": "toy"})


def test_ngram_probabilities_sum_to_one() -> None:
    model = _toy_ngrams()
    words = np.array([i for i in range(len(model.words)) if i != ng.BOS])
    for a, b in [("<s>", "<s>"), ("the", "cat"), ("cat", "the"), ("<unk>", "dog")]:
        history = [np.full(len(words), model.ids[w]) for w in (a, b)]
        assert np.exp(model.log_prob(*history, words)).sum() == pytest.approx(1.0)


def test_ngram_score_counts_unattested_pairs_and_unknown_words() -> None:
    model = _toy_ngrams()
    seen = model.score(ng.sentences("The cat sat on the mat."))
    novel = model.score(ng.sentences("The mat sat on the zebra."))
    assert (seen.pairs, seen.unattested_pairs) == (5, 0)
    assert (novel.pairs, novel.unattested_pairs) == (5, 2)  # "mat sat", "the zebra"
    assert novel.perplexity > seen.perplexity


def test_ngram_model_round_trip(tmp_path: Path) -> None:
    model = _toy_ngrams()
    model.save(tmp_path / "toy.npz")
    again = ng.NgramModel.load(tmp_path / "toy.npz")
    sents = ng.sentences("A dog sat on a log.")
    assert again.score(sents) == model.score(sents)
    assert again.info == {"source": "toy"}


def test_measure_scores_ngrams_around_code_placeholders(nlp: Any) -> None:
    counts = m.measure(
        m.parse(nlp, "The cat uses `cat_mat` on the mat."), None, ngrams=_toy_ngrams()
    )
    assert counts.ngram is not None
    assert counts.ngram.pairs == 4  # the cat, cat uses, on the, the mat: none touch the code
    assert m.rates(counts, [0.2] * 5)["unattested_pairs_per_1k_pairs"] == 250.0  # "cat uses"


def test_ngram_reference_skips_titles_that_differ_only_by_a_disambiguator() -> None:
    from examples.complexity_measures import baseline as b

    assert b._base_title("The Hustler ( film )") == b._base_title("The Hustler")
    assert b._base_title("Tropical Storm Josephine ( 1996 )") == "tropical storm josephine"


def test_human_vs_ai_win_rate_and_auc() -> None:
    from examples.complexity_measures.eval import human_vs_ai as h

    # AI higher twice, human higher once, one tie
    rate = h.win_rate([(2.0, 1.0), (1.0, 2.0), (3.0, 3.0), (5.0, 1.0)])
    assert rate == {"rate": 0.625, "ai_higher": 2, "human_higher": 1, "ties": 1, "sign_test_p": 1.0}
    assert h.auc([2.0, 3.0], [1.0, 3.0]) == 0.625


def test_docs_rewrites_keeps_the_sections_an_edit_rewrote() -> None:
    from examples.complexity_measures.eval import docs_rewrites as d

    body = " ".join(f"Sentence {i} explains the setting in plain words." for i in range(12))
    before = f"# Setup\n\n{body} It is utilized by the system.\n\n# Other\n\n{body}\n"
    after = f"# Setup\n\n{body} The system uses it for every request.\n\n# Other\n\n{body}\n"
    pairs = d.section_pairs(before, after)
    assert [p["section"] for p in pairs] == ["Setup"]  # "Other" did not change
    assert d.easier_share([(2.0, 1.0), (1.0, 2.0), (3.0, 3.0)]) == {
        "rate": 0.5,
        "easier": 1,
        "harder": 1,
        "ties": 1,
        "sign_test_p": 1.0,
    }


@pytest.mark.usefixtures("nlp")
def test_baseline_copies_decider_features_only_from_the_same_documents(tmp_path: Path) -> None:
    from examples.complexity_measures import baseline as b

    docs = []
    for i in (1, 2):  # 250 and 500 words, over MIN_WORDS
        path = tmp_path / f"doc{i}.txt"
        path.write_text("The analysis the committee rejected was prepared by two people. " * 25 * i)
        docs.append(str(path))
    parse_only, earlier, rebuilt = (tmp_path / f"{n}.json" for n in ("a", "b", "c"))
    _toy_ngrams().save(tmp_path / "toy.npz")
    sm = ["--spacy-model", "en_core_web_sm", "--ngrams", str(tmp_path / "toy.npz")]
    b.main([*docs, *sm, "--out", str(parse_only)])

    # Stand in for a run with the decider: same documents, plus a decider column.
    data = json.loads(parse_only.read_text())
    data["corpus"]["decider_features"] = True
    data["features"]["denominal_verbs_per_1k_sentences"] = {"values": [1.0, 2.0]}
    earlier.write_text(json.dumps(data))

    b.main([*docs, *sm, "--decider-from", str(earlier), "--out", str(rebuilt)])
    result = json.loads(rebuilt.read_text())
    assert result["corpus"]["decider_features"] is True
    assert result["corpus"]["ngram_reference"] == {"file": "toy.npz", "source": "toy"}
    assert result["features"]["denominal_verbs_per_1k_sentences"] == {"values": [1.0, 2.0]}
    assert "unattested_pairs_per_1k_pairs" in result["features"]
    assert result["features"].keys() == data["features"].keys()

    with pytest.raises(SystemExit, match="documents is 2, not 1"):
        b.main([docs[0], *sm, "--decider-from", str(earlier), "--out", str(rebuilt)])
