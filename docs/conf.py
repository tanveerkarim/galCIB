"""Sphinx configuration for galCIB documentation."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import galCIB  # noqa: E402

# -- Project information -----------------------------------------------------
project = "galCIB"
author = "Tanveer Karim"
copyright = "2026, Tanveer Karim"
version = galCIB.__version__
release = galCIB.__version__

# -- General configuration ---------------------------------------------------
extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
]

exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "literature/**",
    "HALO_PROFILE_DERIVATIONS.tex",
]

# Render pre-executed verified notebooks from examples/ deterministically.
nb_execution_mode = "off"

# MyST Markdown configuration
myst_enable_extensions = [
    "dollarmath",
    "amsmath",
    "colon_fence",
    "deflist",
]
myst_heading_anchors = 3

# Autodoc / Napoleon configuration
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
}
autodoc_typehints = "description"
autodoc_member_order = "bysource"
autosummary_generate = False
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_use_param = True
napoleon_use_rtype = True

# Copybutton configuration
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# -- Options for HTML output -------------------------------------------------
html_theme = "furo"
html_title = "galCIB"
html_baseurl = "https://tanveerkarim.com/galCIB/"
html_theme_options = {
    "sidebar_hide_name": False,
}
