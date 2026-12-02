"""Repository-relative paths used by every script."""
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RES = os.path.join(ROOT, 'results')
TEX = os.path.join(ROOT, 'tex')
FIGS = os.path.join(TEX, 'figs')
os.makedirs(RES, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)
