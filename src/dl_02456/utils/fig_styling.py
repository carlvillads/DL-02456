"""Setup for matplotlib figures."""

FIGURE_FORMATS = ("png", "svg", "pdf")
# the report is in US Letter sizing, so the dimensions are a little fucked
COLUMNWIDTH = 3.4  # inches
TEXTWIDTH = 7.0  # inches

# rcParams reference: <https://matplotlib.org/stable/users/explain/configuration.html>
# Color reference: <https://matplotlib.org/stable/users/explain/colors/colors.html>
PLOT_STYLE = {
    "figure.figsize": (COLUMNWIDTH, 2.2),  # inches
    "figure.dpi": 250,  # on screen
    "figure.constrained_layout.use": True,  # makes room for a legend below the axes
    "savefig.dpi": 600,  # PNG files
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,  # embed TrueType fonts
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 8,
    "legend.fontsize": 7,
    "legend.title_fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "lines.linewidth": 0.9,
    "lines.markersize": 3.0,
    "grid.linewidth": 0.4,
    "grid.color": "0.88",  # should be more grey
    "legend.frameon": False,
    "legend.handlelength": 1.5,
    "legend.handletextpad": 0.5,
    "legend.labelspacing": 0.3,
    "legend.columnspacing": 1.0,
    "legend.borderaxespad": 0.3,
}
