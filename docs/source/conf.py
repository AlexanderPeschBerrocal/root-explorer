"""Sphinx configuration for the ROOT Explorer user documentation."""

import os
from importlib.metadata import version as distribution_version

project = "ROOT Explorer"
author = "ROOT Explorer contributors"
copyright = "2026, ROOT Explorer contributors"
release = distribution_version("root-explorer")
version = ".".join(release.split(".")[:2])

# Keep this user-facing: no automatic Python API reference.
extensions = ["myst_parser"]
# Dollar-delimited LaTeX is reliably parsed in the Markdown user guides.
myst_enable_extensions = ["dollarmath"]
# Resolve Markdown links to guide sections as well as whole pages.
myst_heading_anchors = 3
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
html_theme = "furo"
# Furo offers an automatic light/dark setting and a visible theme switcher.
# Read the Docs builds "latest" from main, which is ahead of the release whose number
# the package still carries, so do not present it as that release's documentation.
if os.environ.get("READTHEDOCS_VERSION") == "latest":
    html_title = f"{project} development documentation"
else:
    html_title = f"{project} {release} documentation"
