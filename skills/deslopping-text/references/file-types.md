# File types find_long.py reads

Each file type has its own extractor in `scripts/extractors/`. The `KIND` column of the output
is `docstring`, `comment`, `section` or `message`.

- Python: docstrings (`docstring`) and `#` comment blocks (`comment`).
- C-family languages, Rust, Go, Java, Kotlin, Swift, JS, TS, CSS and proto: `//` and `/* */`
  blocks, JSDoc tags and Rust doc comments, all as `comment`.
- Shell, YAML, Dockerfiles, TOML, Terraform, Ruby, Makefiles and similar: `#` comment blocks.
  SQL and Lua: `--` comment blocks. HTML and XML: `<!-- -->` comments.
- Markdown, MDX, reStructuredText and plain text: one `section` per heading. MDX imports,
  exports and `{/* comments */}` are dropped, and JSX tags are removed but their text kept.
- Notebooks: markdown cells and code-cell comments.
- Patches: the patch message (`message`), and the prose in the added lines.
- Any other text file: the whole file if it reads as prose, else its prose-like comment
  blocks. Binaries, lockfiles, data files and `LICENSE` files are skipped.

With `--pr`, the PR description is read as markdown, one `section` per heading, under the
path `PR description`.

Not read: markdown tables, commit messages, string literals (error messages, help text), Lua
and Haskell block comments, and `<script>` comments in Vue and Svelte files.

## How words are counted

Fenced code blocks and URLs are not counted. Inline code counts as one word, and a markdown
link counts as its text. A block is flagged when its count is over `--max-words`.
