"""Offline tests for skills/deslopping-text/scripts/extractors: what prose each file type yields."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "skills" / "deslopping-text" / "scripts")
)

import extractors as ex


def keys(path: str, source: str) -> list[str]:
    return [b.key for b in ex.extract(path, source)]


@pytest.mark.parametrize(
    ("path", "module"),
    [
        ("src/a.py", "python_docs"),
        ("deploy/lambda/function/shim.c", "c_comments"),
        ("web/index.tsx", "c_comments"),
        ("src/lib.rs", "c_comments"),
        ("scripts/build.sh", "shell_comments"),
        (".github/workflows/ci.yml", "yaml_comments"),
        ("deploy/Dockerfile", "dockerfile_comments"),
        ("deploy/Dockerfile.dev", "dockerfile_comments"),
        ("README.md", "markdown_sections"),
        ("image.png", None),
    ],
)
def test_for_path(path: str, module: str | None) -> None:
    found = ex.for_path(path)
    assert (found.__name__.rsplit(".", 1)[-1] if found else None) == module


def test_python_docstrings_and_comments() -> None:
    source = '''"""Module doc."""

# Why this constant exists,
# over two lines.
LIMIT = 3


class A:
    """Class doc."""

    def f(self):
        """Method doc.

        Args:
            x: the input.

        >>> A().f()
        1
        """
        s = "# not a comment"
        return 1  # trailing, skipped
'''
    blocks = {b.key: b for b in ex.extract("a.py", source)}
    assert set(blocks) == {"<module>", "above `LIMIT = 3`", "A", "A.f"}
    assert blocks["above `LIMIT = 3`"].text == "Why this constant exists,\nover two lines."
    assert ">>>" not in blocks["A.f"].text
    assert "x: the input." in blocks["A.f"].text
    assert blocks["A.f"].line == 12


def test_python_that_does_not_parse() -> None:
    with pytest.raises(ex.ExtractError):
        ex.extract("a.py", "def (:\n")


def test_hash_comments_drop_code_directives_and_shebang() -> None:
    source = """#!/bin/sh
# Build the library.
#
#   build.sh SRC BUILD
#
# SRC is the source.
set -eu

# shellcheck disable=SC2086
# Link it all.
gcc $FLAGS
"""
    blocks = ex.extract("build.sh", source)
    assert [b.key for b in blocks] == ["top of file", "above `gcc $FLAGS`"]
    assert "build.sh SRC" not in blocks[0].text
    assert blocks[0].text.split() == "Build the library. SRC is the source.".split()
    assert blocks[1].text == "Link it all."


def test_comment_lists_are_kept() -> None:
    source = """x = 1;
// Two steps:
//   1. The first, which
//      wraps onto a second line.
//   2. The second.
//
// Overrides:
//   key = value (a definition, not prose)
int f(void);
"""
    (block,) = ex.extract("a.c", source)
    assert "1. The first, which\nwraps onto a second line." in block.text
    assert "2. The second." in block.text
    assert "key = value" not in block.text
    assert block.key == "above `int f(void);`"


def test_jsdoc_tags() -> None:
    source = """export const a = 1;
/**
 * Send a request, see {@link Client}.
 *
 * @param {string} url - where to send it.
 * @returns {Promise<void>} when the server answers.
 * @example
 * send("x")
 */
export function send(url: string) {}
"""
    (block,) = ex.extract("a.ts", source)
    paragraphs = [p.strip() for p in block.text.split("\n\n")]
    assert paragraphs == [
        "Send a request, see Client.",
        "where to send it.",
        "when the server answers.",
    ]


def test_rust_doc_comments() -> None:
    source = """//! Crate docs.
use std::fmt;

/// Adds one.
///
/// ```
/// assert_eq!(add(1), 2);
/// ```
pub fn add(x: i32) -> i32 { x + 1 }
"""
    blocks = ex.extract("lib.rs", source)
    assert [b.key for b in blocks] == ["top of file", "above `pub fn add(x: i32) -> i32 { x + 1 }`"]
    assert "```" in blocks[1].text  # the scorer drops fenced code


def test_yaml_and_dockerfile() -> None:
    yml = "name: ci\n# What this runs.\non: push\njobs:\n  a:\n    steps:\n      # Step note.\n      - run: echo '# not one'\n"
    assert keys("ci.yml", yml) == ["above `on: push`", "above `- run: echo '# not one'`"]
    docker = "# syntax=docker/dockerfile:1\n# The base image.\nFROM x\n"
    (block,) = ex.extract("Dockerfile", docker)
    assert block.text == "The base image."


def test_markdown_sections() -> None:
    source = """---
title: x
---
Intro with a [link](http://x) and ![img](a.png).

# Design

| a | b |
|---|---|

## Backends

```sh
# not a heading
```
Body.

Setext
------
More.
"""
    blocks = {b.key: b for b in ex.extract("doc.md", source)}
    assert list(blocks) == ["intro", "Design > Backends", "Design > Setext"]
    assert blocks["intro"].text.strip() == "Intro with a link and ."
    assert "# not a heading" in blocks["Design > Backends"].text
    assert blocks["Design > Setext"].line == 18  # the title line, above its underline


def test_repeated_keys_are_numbered() -> None:
    source = "a = 1\n# One.\nx = 1\n# Two.\nx = 1\n"
    assert keys("a.py", source) == ["above `x = 1`", "above `x = 1` (2)"]


@pytest.mark.parametrize(
    ("path", "module"),
    [
        ("infra/main.tf", "hash_comments"),
        ("pyproject.toml", "hash_comments"),
        ("Makefile", "hash_comments"),
        ("CMakeLists.txt", "hash_comments"),
        ("db/schema.sql", "dash_comments"),
        ("site/index.html", "html_comments"),
        ("styles/app.css", "c_comments"),
        ("docs/index.rst", "plain_text"),
        ("NOTES.txt", "plain_text"),
        ("demo.ipynb", "notebook_cells"),
        ("patches/0001-fix.patch", "patch_files"),
        ("tools/thing.unknownext", "fallback"),
        ("LLAMA_CPP_REV", "fallback"),
        ("package-lock.json", None),
        ("data/rows.csv", None),
        ("model.safetensors", None),
        ("LICENSE", None),
    ],
)
def test_for_path_more_types(path: str, module: str | None) -> None:
    found = ex.for_path(path)
    assert (found.__name__.rsplit(".", 1)[-1] if found else None) == module


def test_patch_message_and_added_lines() -> None:
    source = """From 1234567abc Mon Sep 17 00:00:00 2001
From: A Person <a@example.com>
Date: Mon, 1 Jan 2026 00:00:00 +0000
Subject: [PATCH 1/2] llama: add a key

Adds an optional key that chooses which layers run non-causal.

Signed-off-by: A Person <a@example.com>
---
 src/a.cpp | 3 +++
 1 file changed

diff --git a/src/a.cpp b/src/a.cpp
--- a/src/a.cpp
+++ b/src/a.cpp
@@ -1,3 +1,6 @@
 int x;
+// The key is read after the architecture's own settings,
+// so it can override them.
+int y;
 int z;
"""
    blocks = {b.key: b for b in ex.extract("0001.patch", source)}
    assert blocks["patch message"].text.split() == (
        "llama: add a key Adds an optional key that chooses which layers run non-causal.".split()
    )
    added = blocks["src/a.cpp: above `int y;`"]
    assert (
        added.text
        == "The key is read after the architecture's own settings,\nso it can override them."
    )
    assert added.line == 18


def test_patch_python_fragment_falls_back_to_comments() -> None:
    source = """diff --git a/m.py b/m.py
--- a/m.py
+++ b/m.py
@@ -10,2 +10,4 @@ def f(
+    # Explain the change in a full sentence here.
+    x = call(
"""
    (block,) = ex.extract("x.diff", source)
    assert block.text == "Explain the change in a full sentence here."


def test_dash_and_html_comments() -> None:
    sql = "-- Users who signed up this year.\n-- One row per user.\nSELECT * FROM users;\n"
    assert [b.text for b in ex.extract("q.sql", sql)] == [
        "Users who signed up this year.\nOne row per user."
    ]
    html = "<div>\n  <!--\n    Shown only to admins,\n    who can edit the page.\n  -->\n  <p>Hi</p>\n</div>\n"
    (block,) = ex.extract("a.html", html)
    assert block.text.split() == "Shown only to admins, who can edit the page.".split()
    assert block.key == "above `<p>Hi</p>`"


def test_plain_text_and_rst() -> None:
    rst = """Title
=====

Some prose that explains the tool.

.. note::

   An indented directive body, dropped.

Usage
-----

::

    run --fast

The tool reads :ref:`the config <config>` first.
"""
    blocks = {b.key: b for b in ex.extract("doc.rst", rst)}
    assert list(blocks) == ["Title", "Usage"]
    assert blocks["Title"].text == "Some prose that explains the tool."
    assert blocks["Usage"].text == "The tool reads the config <config> first."
    reqs = "numpy>=1.0\nrequests==2.31\n"
    assert ex.extract("requirements.txt", reqs) == []


def test_notebook_cells() -> None:
    import json

    nb = {
        "cells": [
            {"cell_type": "markdown", "source": ["# Setup\n", "Load the data first.\n"]},
            {
                "cell_type": "code",
                "source": "# Keep only rows with a label.\ndf = df[df.y.notna()]\n",
            },
            {"cell_type": "raw", "source": "ignored"},
        ]
    }
    blocks = ex.extract("a.ipynb", json.dumps(nb))
    assert [(b.key, b.text.strip(), b.line) for b in blocks] == [
        ("cell 1: Setup", "Load the data first.", 1),
        ("cell 2: top of file", "Keep only rows with a label.", 2),
    ]


def test_fallback() -> None:
    prose = "This file explains the release steps. Run them in order, and check each one.\n"
    (block,) = ex.extract("RELEASING", prose)
    assert block.text.strip() == prose.strip()
    conf = "; The cache size, in megabytes, for each worker.\ncache = 64\n; a/b/c.d\nx = 1\n"
    assert [b.text for b in ex.extract("app.weird", conf)] == [
        "The cache size, in megabytes, for each worker."
    ]
    assert ex.extract("LLAMA_CPP_REV", "c56be864a1b2\n") == []
    assert ex.extract("blob.weird", "abc\x00def") == []


def test_mdx() -> None:
    source = """import { Tabs } from '@theme/Tabs';
export const meta = {
  sidebar: true,
};

# Deploy

{/* a note for editors */}
The limit is {props.maxTokens} tokens, not `{literal}`.

<Callout type="warning">
Cold starts take minutes.
</Callout>

```jsx
import X from "y";
```
"""
    assert ex.for_path("docs/deploy.mdx").__name__.endswith("mdx_sections")
    (block,) = ex.extract("deploy.mdx", source)
    assert block.key == "Deploy"
    assert block.line == 6
    text = block.text
    assert "@theme" not in text and "sidebar" not in text and "editors" not in text
    assert "The limit is `props.maxTokens` tokens, not `{literal}`." in text
    assert "Cold starts take minutes." in text
    assert 'import X from "y";' in text  # fenced code is left for the scorer to drop
