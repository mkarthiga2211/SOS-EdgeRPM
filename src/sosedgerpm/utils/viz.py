import matplotlib.pyplot as plt
import seaborn as sns
 
def set_ieee_style():
    """Sets matplotlib defaults to IEEE style for publications."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.titlesize": 12,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.format": "pdf",
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.7
    })
    sns.set_palette("viridis")
