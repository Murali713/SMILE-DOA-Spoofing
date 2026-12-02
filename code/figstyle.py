"""Figure style for the manuscript.
Every figure is drawn at its printed width (one column 3.487 in, two columns 7.14 in)
and included at scale 1, so the 10 pt fonts below are the printed sizes and match the
10 pt manuscript text.  Times-like serif (TeX Gyre Termes / STIX) as in IEEEtran."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib._mathtext as _mt
_mt.SHRINK_FACTOR = 1.0     # sub- and superscripts at the full 10 pt, like all other figure text
FS = 10
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['TeX Gyre Termes', 'STIXGeneral'],
    # every figure text in bold: labels, titles, legends, tick numbers and mathematics
    'font.weight': 'bold', 'axes.labelweight': 'bold', 'axes.titleweight': 'bold', 'figure.titleweight': 'bold',
    'mathtext.fontset': 'custom', 'mathtext.rm': 'STIXGeneral:bold', 'mathtext.it': 'STIXGeneral:italic:bold',
    'mathtext.bf': 'STIXGeneral:bold', 'mathtext.sf': 'STIXGeneral:bold', 'mathtext.default': 'it', 'mathtext.fallback': 'stix',
    'font.size': FS, 'axes.labelsize': FS, 'axes.titlesize': FS, 'legend.fontsize': FS, 'xtick.labelsize': FS,
    'ytick.labelsize': FS, 'figure.titlesize': FS, 'legend.title_fontsize': FS,
    # sharp, dark strokes; no faint grid lines
    'axes.linewidth': 1.0, 'xtick.major.width': 1.0, 'ytick.major.width': 1.0, 'xtick.major.size': 3.5, 'ytick.major.size': 3.5,
    'xtick.color': 'black', 'ytick.color': 'black', 'axes.edgecolor': 'black', 'text.color': 'black', 'axes.labelcolor': 'black',
    'axes.grid': False, 'lines.linewidth': 1.9, 'lines.markersize': 5.0, 'patch.linewidth': 1.0,
    'legend.frameon': True, 'legend.framealpha': 1.0, 'legend.edgecolor': 'black', 'legend.fancybox': False,
    'legend.handlelength': 1.6, 'legend.borderpad': 0.3, 'legend.labelspacing': 0.25,
    'legend.columnspacing': 0.9, 'legend.handletextpad': 0.4, 'xtick.major.pad': 2, 'ytick.major.pad': 2,
    'axes.labelpad': 2, 'axes.titlepad': 3, 'savefig.bbox': None, 'savefig.pad_inches': 0.0,
    'pdf.fonttype': 42, 'figure.dpi': 100})
COL = {'MUSIC': '#1f4fbf', 'ESPRIT': '#e0480c', 'ANM-AS': '#00918a', 'Pavel-FBSS': '#a86b00',
       'FTMR-AS': '#d81b60', 'StructCov-AS': '#3f7f00', 'SMILE': '#5b21b6', 'CRB': '#000000',
       'MDL-MUSIC': '#757575', 'FBSS-AS': '#757575', 'SBL-AS': '#757575', 'IAA-AS': '#757575', 'root-MUSIC': '#757575', 'Tyler-MUSIC': '#757575'}
# dark, saturated categorical palette (validated: lightness band, chroma, CVD and normal-vision separation, contrast)
SRC, SPF = '#0d3c9e', '#b71c1c'     # source and spoofer in schematic panels
MK = {'MUSIC': 'o', 'ESPRIT': 's', 'ANM-AS': 'X', 'Pavel-FBSS': 'v', 'FTMR-AS': 'D', 'StructCov-AS': 'P', 'SMILE': '*', 'CRB': None}
SHORT = {'MUSIC': 'MUSIC', 'ESPRIT': 'ESPRIT', 'ANM-AS': 'ANM', 'Pavel-FBSS': 'Pavel', 'FTMR-AS': 'FTMR',
         'StructCov-AS': 'StructCov', 'SMILE': 'SMILE', 'CRB': 'CRB'}
W1, W2 = 3.487, 7.14          # IEEEtran column and text width (inches)
def style(name):
    d = dict(color=COL[name], marker=MK.get(name), label=name)
    if name == 'SMILE':
        d.update(lw=2.7, markersize=8.5, zorder=10, label='SMILE (proposed)')
    if name == 'CRB':
        d.update(ls='--', lw=1.8, label='CRB')
    return d
def save(fig, path):
    """Save at the exact figure size (no cropping), as PDF and PNG preview."""
    fig.savefig(path + '.pdf'); fig.savefig(path + '.png', dpi=200)
