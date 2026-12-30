"""Offline tests for skills/deslopping-text/scripts/check_facts.py: which facts it reads from a
text, and what it reports when a rewrite drops or adds one."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "skills" / "deslopping-text" / "scripts")
)

import check_facts as cf


def facts(text: str) -> set[cf.Fact]:
    return set(cf.facts(text))


def test_reads_each_kind_of_fact() -> None:
    text = (
        "Run `pip install x`, then read [the guide](../hooks/), https://x.dev/a and docs/a.md.\n"
        "```bash\nls 3\n```\n"
        "3 retries take 2.5 s, five tries, 50% of 1,000 requests and ``a`b``.\n"
    )
    assert facts(text) == {
        ("code", "pip install x"),
        ("link", "../hooks/"),
        ("url", "https://x.dev/a"),
        ("path", "docs/a.md"),
        ("code block", "```bash\nls 3\n```"),
        ("number", "3"),
        ("number", "2.5"),
        ("number", "five"),
        ("number", "50%"),
        ("number", "1,000"),
        ("code", "a`b"),
    }


def test_sentence_punctuation_is_not_part_of_a_url_or_path() -> None:
    assert facts("See https://x.dev/a. Edit docs/a.md, then run ./run.sh!") == {
        ("url", "https://x.dev/a"),
        ("path", "docs/a.md"),
        ("path", "./run.sh"),
    }


@pytest.mark.parametrize(
    "text",
    [
        "Use and/or the interrupt/resume system.",
        "Steps:\n\n1. Install it\n2) Run it\n> 3. Quote it\n",
        "It is often one step, e.g. this one.",
    ],
)
def test_prose_slashes_list_numbers_and_other_words_are_not_facts(text: str) -> None:
    assert facts(text) == set()


def test_a_fact_keeps_its_form_when_only_the_markup_around_it_changes() -> None:
    assert facts("See https://x.dev/a.") == facts("See [the docs](https://x.dev/a).")
    assert facts("```bash\nls\n```\n") == facts("- List it:\n\n  ```bash\n  ls\n  ```\n")
    assert facts("```bash\nls\n> x\n```\n") == facts("> Note:\n>\n> ```bash\n> ls\n> > x\n> ```\n")
    assert facts("Run `docker stop` now.") == facts("Run `docker\n  stop` now.")
    assert facts("Five modes.") == facts("It has five modes.")


def test_facts_record_the_line_each_first_appears_on() -> None:
    assert cf.facts("Intro.\n\n```\na\n```\nSet `x` to 3, then `x` again.\n") == {
        ("code block", "```\na\n```"): 3,
        ("code", "x"): 6,
        ("number", "3"): 6,
    }


def test_main_reports_dropped_and_added_facts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    original, rewrite = tmp_path / "a.md", tmp_path / "b.md"
    original.write_text("Intro.\n\nSet `retries` to 3 in config.toml.\n")
    rewrite.write_text("Intro.\n\nSet `retries` to three in config.toml.\n")
    assert cf.main([str(original), str(rewrite)]) == 1
    assert capsys.readouterr().out.splitlines() == [
        f"{original}:3: dropped number: 3",
        f"{rewrite}:3: added number: three",
        "kept 2 of 3 facts, added 1",
    ]


def test_main_exits_0_when_every_fact_is_kept(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    original, rewrite = tmp_path / "a.md", tmp_path / "b.md"
    original.write_text("Set `retries` to 3. If `retries` is 3, it stops.\n")
    rewrite.write_text("Set `retries` to 3, and it stops at 3.\n")
    assert cf.main([str(original), str(rewrite)]) == 0
    assert capsys.readouterr().out == "all 2 facts kept\n"
