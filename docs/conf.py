# BinaryBrain5 documentation (Sphinx)
#
#                                 Copyright (C) 2018-2026 by Ryuji Fuchikami
#                                 https://github.com/ryuz
#                                 ryufuchi@gmail.com

import os
import pathlib
import re

_cargo = (pathlib.Path(__file__).resolve().parent.parent / "Cargo.toml").read_text(encoding="utf-8")

project = "BinaryBrain5"
author = "Ryuji Fuchikami"
copyright = "2018-2026, Ryuji Fuchikami"
release = re.search(r'^version\s*=\s*"([^"]+)"', _cargo, re.M).group(1)
version = release

# The pages are written in Japanese; `DOCS_LANGUAGE=en` builds the English
# edition from the translations in locale/en (gettext). Pages without a
# translation file are shown in Japanese with a notice.
language = os.environ.get("DOCS_LANGUAGE", "ja")
locale_dirs = ["locale/"]
gettext_compact = False
gettext_location = False  # no source paths in the .pot/.po files
_messages = pathlib.Path(__file__).resolve().parent / "locale" / "en" / "LC_MESSAGES"
_translated = sorted(
    p.relative_to(_messages).with_suffix("").as_posix() for p in _messages.rglob("*.po")
)

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
]

# The API reference imports the installed `binarybrain5` extension.
autodoc_default_options = {"member-order": "alphabetical"}
autodoc_typehints = "none"
napoleon_google_docstring = True
napoleon_numpy_docstring = False

source_suffix = {".md": "markdown"}
root_doc = "index"
default_role = "py:obj"
exclude_patterns = ["_build", "requirements.txt", "locale"]  # locale: translations and their README
templates_path = ["_templates"]

myst_enable_extensions = [
    "dollarmath",
    "colon_fence",
]
myst_heading_anchors = 3

html_theme = "sphinx_rtd_theme"
html_title = f"BinaryBrain5 {release}"
html_context = {
    "display_github": True,
    "github_user": "ryuz",
    "github_repo": "BinaryBrain5",
    "github_version": "master",
    "conf_py_path": "/docs/",
    "translated_pages": _translated,
}


# The docstrings are Japanese: inline markup such as `name` sits between
# characters without spaces, which reStructuredText does not accept. An
# escaped space (removed from the output) marks the boundaries.
_BEFORE = re.compile(r"(?<=[^\s\\(\[{'\"<])(`[^`]+`)")
_AFTER = re.compile(r"(`[^`]+`)(?=[^\s.,:;!?)\]}'\"\\-])")


def _mark_inline_boundaries(app, what, name, obj, options, lines):
    for i, line in enumerate(lines):
        line = _BEFORE.sub(r"\\ \1", line)
        lines[i] = _AFTER.sub(r"\1\\ ", line)


def setup(app):
    app.connect("autodoc-process-docstring", _mark_inline_boundaries)
