# coding: utf-8
# Licensed under a 3-clause BSD style license - see LICENSE.rst
#
# Documentation build configuration, on top of the sphinx-astropy defaults

import sys
import datetime
import types

# Mock JAX if it is not installed
def _ensure_module(name, attrs=None):
    if name in sys.modules:
        mod = sys.modules[name]
    else:
        mod = types.ModuleType(name)
        sys.modules[name] = mod
    if attrs:
        for key, value in attrs.items():
            setattr(mod, key, value)
    return mod

try:
    import jax  # noqa: F401
    from jax.interpreters import xla as _jax_xla  # noqa: F401
    if not hasattr(_jax_xla, "pytype_aval_mappings"):
        _jax_xla.pytype_aval_mappings = {}
except Exception:
    _ensure_module("jax")
    _ensure_module("jax.interpreters")
    _ensure_module("jax.interpreters.xla", {"pytype_aval_mappings": {}})

from exo_skryer import __version__

try:
    from sphinx_astropy.conf.v2 import *  # noqa
except ImportError:
    print('ERROR: the documentation requires the sphinx-astropy package to '
          'be installed')
    sys.exit(1)

highlight_language = 'python3'


# Files to ignore
exclude_patterns.append('_templates')  # noqa
exclude_patterns.append('psf_spec/*')  # noqa
exclude_patterns.append('api/exo_skryer.sampler_*')  # noqa

plot_formats = ['png', 'hires.png', 'pdf', 'svg']


project = 'exo_skryer'
author = 'Elspeth K. H. Lee'
copyright = '{0}, {1}'.format(
    datetime.datetime.now().year, author)

__import__(project)
package = sys.modules[project]

release = __version__
dev = "dev" in release
version = '.'.join(release.split('.')[:2])


html_sidebars = {
    "**": []
}


html_title = '{0}'.format(project)

htmlhelp_basename = project + 'doc'

modindex_common_prefix = ["exo_skryer."]


latex_documents = [('index', project + '.tex', project + u' Documentation',
                    author, 'manual')]


man_pages = [('index', project.lower(), project + u' Documentation',
              [author], 1)]


extensions += [   # noqa
    'matplotlib.sphinxext.plot_directive',
    'sphinx.ext.graphviz',
]

github_issues_url = 'https://github.com/bmorris3/fleck/issues/'

release = __version__
dev = "dev" in release

html_copy_source = False

html_theme_options.update(  # noqa: F405
    {
        "github_url": "https://github.com/ELeeAstro/exo_skryer",
        "use_edit_page_button": True,
    }
)

html_context = {
    "default_mode": "light",
    "to_be_indexed": ["stable", "latest"],
    "is_development": dev,
    "github_user": "ELeeAstro",
    "github_repo": "exo_skryer",
    "github_version": "main",
    "doc_path": "docs",
}

html_logo = "logo/logo.png"
html_favicon = "logo/logo.ico"

autosectionlabel_prefix_document = True
autoclass_content = 'both'

numpydoc_show_class_members = False
autodoc_inherit_docstrings = True
autodoc_mock_imports = [
    "anesthetic",
    "blackjax",
    "jax",
    "jaxlib",
    "numpyro",
    "pymultinest",
    "ultranest",
]
autosummary_mock_imports = [
    "anesthetic",
    "blackjax",
    "jax",
    "jaxlib",
    "numpyro",
    "pymultinest",
    "ultranest",
]

intersphinx_mapping = {
    "jax": ["https://jax.readthedocs.io/en/latest/", None],
    "numpy": ["https://numpy.org/doc/stable/", None],
}
