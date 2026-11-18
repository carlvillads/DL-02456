"""Setup for matplotlib figures."""

FIGURE_FORMATS = ("png", "svg", "pdf")

# rcParams reference: <https://matplotlib.org/stable/users/explain/configuration.html>
# Color reference: <https://matplotlib.org/stable/users/explain/colors/colors.html>
PLOT_STYLE = {
    "figure.figsize": (6.0, 3.0),
    "figure.dpi": 150,  # on screen
    "savefig.dpi": 300,  # PNG files
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,  # embed TrueType fonts
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
}
