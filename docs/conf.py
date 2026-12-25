"""Sphinx configuration for the createllm docs at https://khushaljethava.work/createllm/."""

import os
import sys

sys.path.insert(0, os.path.abspath('../src'))

import createllm

project = 'createllm'
author = 'Khushal Jethava'
copyright = '2025, Khushal Jethava'
version = release = createllm.__version__
language = 'en'

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.viewcode',
    'sphinx_sitemap',  # sitemap.xml for search engines
    'sphinxext.opengraph',  # og:/twitter: tags for link previews
    'notfound.extension',  # 404.html that works at any URL depth
]

exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store', 'superpowers']
autodoc_member_order = 'bysource'

# --- HTML / SEO -------------------------------------------------------------
html_baseurl = 'https://khushaljethava.work/createllm/'  # also emits <link rel="canonical">
html_title = 'createllm'  # appended to every page <title>; keep short
html_theme = 'alabaster'
html_theme_options = {
    'description': 'Train your own GPT-style language model from scratch in Python.',
    'github_user': 'khushaljethava',
    'github_repo': 'createllm',
    'github_button': True,
    'fixed_sidebar': True,
}
html_show_sourcelink = False  # don't publish raw .rst files as crawlable pages

sitemap_url_scheme = '{link}'  # no /en/ prefix: the site isn't versioned or translated
sitemap_excludes = ['search.html', 'genindex.html', 'py-modindex.html', '404.html', '_modules/*']

ogp_site_url = html_baseurl
ogp_site_name = 'createllm'
ogp_type = 'website'
ogp_enable_meta_description = True  # og:description from each page's `.. meta:: :description:`

notfound_urls_prefix = '/createllm/'
