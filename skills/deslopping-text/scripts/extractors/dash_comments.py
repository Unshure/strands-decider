"""`--` comment blocks: SQL, Lua, Haskell, Elm, Ada and the like.

Lua's `--[[ ]]` and Haskell's `{- -}` block comments are not read yet; their line comments are.
"""

from __future__ import annotations

from ._common import Block, line_comment_blocks

SUFFIXES = (".sql", ".lua", ".hs", ".lhs", ".elm", ".ada", ".adb", ".ads", ".vhd", ".vhdl")
NAMES = ()


def extract(source: str) -> list[Block]:
    return line_comment_blocks(source, "--")
