"""Fetch the human-written software docs behind the docs baseline, as the text a reader sees.

Each source is a public repository pinned to its last commit before 30 November 2022, when
ChatGPT was released, so its pages were written by people. Only the docs folders are fetched,
with a shallow, sparse git checkout. Each page loses the site generator's syntax (front matter,
template tags, shortcodes, component imports) and is written as markdown to

    <out>/reference/<project>/...   pages for the n-gram reference
    <out>/baseline/<project>/...    pages the baseline scores

No project is in both, so the reference has never seen the baseline's projects, just as it has
never seen the docs you score. `<out>/manifest.json` gives each source's commit, license, pages
and words. Then build the reference and the baseline:

    python examples/complexity_measures/docs_corpus.py
    python examples/complexity_measures/baseline.py --build-ngrams \\
        --ngrams skills/deslopping-text/scripts/baselines/docs-ngrams.npz \\
        --name "8 software-docs projects before 2022-11-30 (docs_corpus.py reference split)" \\
        ~/.cache/strands-decider/docs/corpus/reference
    python examples/complexity_measures/baseline.py ~/.cache/strands-decider/docs/corpus/baseline \\
        --spacy-model en_core_web_sm \\
        --ngrams skills/deslopping-text/scripts/baselines/docs-ngrams.npz \\
        --name "Software docs: 9 projects before 2022-11-30 (docs_corpus.py baseline split)" \\
        --out skills/deslopping-text/scripts/baselines/docs.json
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "skills" / "deslopping-text" / "scripts")
)

from measure import prepare

CACHE = Path.home() / ".cache" / "strands-decider" / "docs"


@dataclass(frozen=True)
class Source:
    project: str
    repo: str
    commit: str
    license: str
    split: str
    """`reference` (n-gram counts) or `baseline` (the scored pages)."""
    include: tuple[str, ...]
    """Sparse-checkout patterns, as in `.gitignore`; a leading `!` excludes."""


SOURCES = (
    Source(
        "rust-rfcs",
        "rust-lang/rfcs",
        "5963091b646bcf7a8d0c32d6fad388efc54a2369",
        "MIT OR Apache-2.0",
        "reference",
        ("/text/*.md",),
    ),
    Source(
        "swift-evolution",
        "apple/swift-evolution",
        "01a916cc1a1455eb1877dc9219add66e12bd0dba",
        "Apache-2.0",
        "reference",
        ("/proposals/*.md",),
    ),
    Source(
        "kubernetes",
        "kubernetes/website",
        "d9cb7a7868f97fd37fa570e02c558c3c23b8765b",
        "CC-BY-4.0",
        "reference",
        ("/content/en/docs/**/*.md", "!/content/en/docs/reference/**"),
    ),
    Source(
        "docker",
        "docker/docs",
        "1d877601b14772ddfc7cd2b3a6e9eff6f4245a1b",
        "Apache-2.0",
        "reference",
        ("/**/*.md", "!/_*/**", "!**/reference/**", "!**/release-notes*", "!/README.md"),
    ),
    Source(
        "rust-book",
        "rust-lang/book",
        "72b2348d78082d6a09a666a64578655efbdc17c3",
        "MIT OR Apache-2.0",
        "reference",
        ("/src/*.md",),
    ),
    Source(
        "cargo",
        "rust-lang/cargo",
        "d28c9b8bc168fa41cf4663fa0a37f15232b5c5c9",
        "MIT OR Apache-2.0",
        "reference",
        ("/src/doc/src/**/*.md", "!/src/doc/src/commands/**"),
    ),
    Source(
        "rustc-dev-guide",
        "rust-lang/rustc-dev-guide",
        "5d2d8985348740dd272a37923768c79913ca27f3",
        "MIT OR Apache-2.0",
        "reference",
        ("/src/**/*.md",),
    ),
    Source(
        "angular",
        "angular/angular",
        "0ff5d972cdd20428d647a94c6c769c0759cfd49c",
        "CC-BY-4.0",
        "reference",
        ("/aio/content/guide/*.md",),
    ),
    Source(
        "fastapi",
        "tiangolo/fastapi",
        "83bcdc40d853e50752d4d4a30bbc8b23a8dbc4c1",
        "MIT",
        "baseline",
        (
            "/docs/en/docs/**/*.md",
            "!/docs/en/docs/release-notes.md",
            "!/docs/en/docs/external-links.md",
            "!/docs/en/docs/fastapi-people.md",
        ),
    ),
    Source(
        "transformers",
        "huggingface/transformers",
        "ab9fe45236cd99b8797df78219438f8f6662bb42",
        "Apache-2.0",
        "baseline",
        (
            "/docs/source/en/**/*.mdx",
            "!/docs/source/en/index.mdx",
            "!/docs/source/en/model_doc/**",
            "!/docs/source/en/main_classes/**",
            "!/docs/source/en/internal/**",
        ),
    ),
    Source(
        "vue",
        "vuejs/docs",
        "b049d31f940a040712d6da256099c12a862c0663",
        "MIT",
        "baseline",
        ("/src/guide/**/*.md",),
    ),
    Source(
        "react",
        "reactjs/reactjs.org",
        "f35d831c928b1332e180f0a604caba661be78b91",
        "CC-BY-4.0",
        "baseline",
        ("/content/docs/**/*.md",),
    ),
    Source(
        "electron",
        "electron/electron",
        "42ca25c338c0f8ae3d09be263ad47ba7e0094b14",
        "MIT",
        "baseline",
        ("/docs/tutorial/*.md",),
    ),
    Source(
        "spacy",
        "explosion/spaCy",
        "6f9d630f7e9c11d8d5f7ba37e3764ef3630c172d",
        "MIT",
        "baseline",
        ("/website/docs/usage/*.md",),
    ),
    Source(
        "pydantic",
        "pydantic/pydantic",
        "caa318c9089e1ffe2ef5d3fdcf2623885f8bd2a8",
        "MIT",
        "baseline",
        ("/docs/**/*.md",),
    ),
    Source(
        "go-proposals",
        "golang/proposal",
        "1adb1282df4efb76e4d4da0032cc3a4ac5606693",
        "BSD-3-Clause",
        "baseline",
        ("/design/*.md",),
    ),
    Source(
        "deno",
        "denoland/manual",
        "7ecb7fde3a161932f5b088758674cb2f5932f492",
        "MIT",
        "baseline",
        ("/**/*.md", "!/README.md"),
    ),
)


def fetch(source: Source, repos: Path) -> Path:
    """A shallow, sparse checkout of `source.include` at `source.commit`, fetched once."""
    root = repos / f"{source.project}-{source.commit[:12]}"
    if (root / ".fetched").exists():
        return root
    shutil.rmtree(root, ignore_errors=True)  # an earlier fetch that did not finish
    root.mkdir(parents=True)

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(root), *args], check=True)

    git("init", "-q")
    git("remote", "add", "origin", f"https://github.com/{source.repo}.git")
    git("config", "core.sparseCheckout", "true")
    git("config", "core.sparseCheckoutCone", "false")
    (root / ".git" / "info").mkdir(exist_ok=True)
    (root / ".git" / "info" / "sparse-checkout").write_text("\n".join(source.include) + "\n")
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", source.commit)
    git("-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD")
    (root / ".fetched").touch()
    return root


_FRONT_MATTER = re.compile(r"\A(---|\+\+\+)[ \t]*\n.*?\n\1[ \t]*\n", re.DOTALL)
_CODE_ELEMENT = re.compile(r"<(code-example|code-tabs)\b[^>]*>.*?</\1>", re.DOTALL)  # Angular
_JSX_COMMENT = re.compile(r"\{/\*.*?\*/\}", re.DOTALL)
_INCLUDE = re.compile(r"\{\{#.*?\}\}|\{!.*?!\}", re.DOTALL)  # mdBook, mkdocs
_SHORTCODE_TEXT = re.compile(r"\{\{[<%][^}]*?\btext=\"([^\"]*)\"[^}]*?[>%]\}\}")  # Hugo
_SHORTCODE_LINE = re.compile(r"^[ \t]*\{\{[<%].*?[>%]\}\}[ \t]*$", re.MULTILINE)
_SHORTCODE = re.compile(r"\{\{[<%].*?[>%]\}\}", re.DOTALL)
_LIQUID = re.compile(r"\{%.*?%\}", re.DOTALL)  # Jekyll
_KRAMDOWN = re.compile(r"\{:[^}]*\}")  # Jekyll attributes: {: target="_blank" }
_CONTAINER = re.compile(
    r"^[ \t]*(?::{3,}|!{3}|\?{3}\+?|={3}[ \t]+\"[^\"\n]*\")[^\n]*$", re.MULTILINE
)  # ::: tip, !!! note, ??? note, === "tab"
_EMPTY_LINK = re.compile(r"\[\]\([^)]*\)")
_HEADING_ID = re.compile(r"[ \t]*\{#[\w.-]+\}")  # ## Props {#props}
_DOC_BUILDER_LINK = re.compile(r"\[(`[^`\n]+`)\](?![(\[])")  # transformers: [`Trainer`]
_ESM = re.compile(r"^(?:import|export)\b.*$", re.MULTILINE)
_CODE = re.compile(r"^[ \t]*(`{3,}|~{3,}).*?^[ \t]*\1[ \t]*$|`+[^`\n]+`+", re.DOTALL | re.MULTILINE)
_EXPRESSION = re.compile(r"\{\{[^{}\n]*\}\}|\{[^{}\n]*\}")  # {{ site.version }}, MDX {props}


def drop_tab_indented_code(text: str) -> str:
    """Drop indented code blocks that start with a tab after a blank line, as Go's designs use."""
    out: list[str] = []
    in_code = False
    for line in text.split("\n"):
        if line.startswith("\t") and (in_code or not out or not out[-1].strip()):
            in_code = True
        elif not (in_code and not line.strip()):
            in_code = False
            out.append(line)
    return "\n".join(out)


def clean(text: str, mdx: bool = False) -> str:
    """The page's markdown without the syntax its site generator replaces.

    Shortcodes and template expressions inside a sentence become inline code, which the scorer
    reads as the word `code`; those on a line of their own, and every other tag, are dropped.
    An MDX page also loses its `import` and `export` lines. Fenced and inline code stay: the
    scorer drops the first and reads the second as `code`.
    """
    for pattern, repl in (
        (_FRONT_MATTER, ""),
        (_CODE_ELEMENT, ""),
        (_JSX_COMMENT, ""),
        (_INCLUDE, ""),
        (_SHORTCODE_TEXT, r"\1"),
        (_SHORTCODE_LINE, ""),
        (_SHORTCODE, "`x`"),
        (_LIQUID, ""),
        (_KRAMDOWN, ""),
        (_CONTAINER, ""),
        (_EMPTY_LINK, ""),
        (_HEADING_ID, ""),
        (_DOC_BUILDER_LINK, r"\1"),
    ):
        text = pattern.sub(repl, text)
    if mdx:
        text = _ESM.sub("", text)
    out, last = [], 0
    for code in _CODE.finditer(text):  # braces inside code are code, not template syntax
        out += [_EXPRESSION.sub("`x`", text[last : code.start()]), code.group()]
        last = code.end()
    text = "".join([*out, _EXPRESSION.sub("`x`", text[last:])])
    return html.unescape(drop_tab_indented_code(text))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", type=Path, default=CACHE / "corpus")
    parser.add_argument("--repos", type=Path, default=CACHE / "repos")
    args = parser.parse_args(argv)

    manifest = {}
    for source in SOURCES:
        root = fetch(source, args.repos)
        dest = args.out / source.split / source.project
        shutil.rmtree(dest, ignore_errors=True)
        pages = words = 0
        for path in sorted(root.rglob("*.md*")):
            if path.suffix not in (".md", ".mdx") or ".git" in path.parts:
                continue
            text = clean(path.read_text(errors="replace"), mdx=path.suffix == ".mdx")
            out = (dest / path.relative_to(root)).with_suffix(".md")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text)
            pages += 1
            words += len(prepare(text).split())
        manifest[source.project] = {
            "repo": source.repo,
            "commit": source.commit,
            "license": source.license,
            "split": source.split,
            "pages": pages,
            "words": words,
        }
        print(f"{source.split:>9} {source.project:<16} {pages:>5} pages {words:>9,} words")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    for split in ("reference", "baseline"):
        chosen = [m for m in manifest.values() if m["split"] == split]
        print(
            f"{split}: {sum(m['pages'] for m in chosen):,} pages, "
            f"{sum(m['words'] for m in chosen):,} words"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
