"""`#` comment blocks in config files, build files and other `#`-comment languages.

Shell, YAML and Dockerfiles have their own modules for their few special lines; this one
covers the rest: TOML, INI, Terraform/HCL, Ruby, Perl, R, PowerShell, Makefiles, CMake, Nix,
`.properties`, `.gitignore`-style files, CODEOWNERS and the like.
"""

from __future__ import annotations

from ._common import Block, hash_comment_blocks

SUFFIXES = (
    ".toml",
    ".ini",
    ".cfg",
    ".conf",
    ".tf",
    ".tfvars",
    ".hcl",
    ".rb",
    ".rake",
    ".gemspec",
    ".pl",
    ".pm",
    ".r",
    ".ps1",
    ".psm1",
    ".mk",
    ".cmake",
    ".nix",
    ".properties",
    ".env",
    ".gitignore",
    ".dockerignore",
    ".gitattributes",
    ".editorconfig",
    ".jl",
    ".ex",
    ".exs",
    ".cr",
    ".nim",
    ".tcl",
    ".awk",
)
NAMES = (
    "Makefile",
    "GNUmakefile",
    "CMakeLists.txt",
    "Gemfile",
    "Rakefile",
    "Justfile",
    "justfile",
    "Brewfile",
    "Vagrantfile",
    "Procfile",
    "CODEOWNERS",
    ".env.example",
    ".gitignore",
    ".dockerignore",
    ".gitattributes",
    ".editorconfig",
    ".npmrc",
    ".bazelrc",
    "BUILD",
    "BUILD.bazel",
    "WORKSPACE",
)


def extract(source: str) -> list[Block]:
    return hash_comment_blocks(source, skip_first_line=True)
