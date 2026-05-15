import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

def draw_tft_detail():
    plt.style.use('reports/figures/style/style.mplstyle')
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    # Blocks definition (Y-centered)
    # [Name, Color, Shape, Tier]
    blocks = [
        ["Input ECG", "#F5F5F5", "(B, 12, 2500)", "END"],
        ["Conv1D Encoder", "#FFE0B2", "(B, 100, 128)", "END"],
        ["VSN (XAI)", "#FFE0B2", "(B, 100, 128)", "END"],
        ["Offloading Logic", "#FFCDD2", "Uncertainty Check", "END/NEAR"],
        ["4-Head Attention", "#C8E6C9", "(B, 100, 256)", "NEAR"],
        ["Position-wise FFN", "#C8E6C9", "(B, 100, 256)", "NEAR"],
        ["Global Pool", "#BBDEFB", "(B, 256)", "FAR"],
        ["Softmax Head", "#BBDEFB", "(B, 5)", "FAR"]
    ]

    y = 90
    step = 10
    width = 40
    height = 6
    x_center = 50

    for i, (name, color, shape, tier) in enumerate(blocks):
        # Draw Box
        rect = patches.FancyBboxPatch((x_center - width/2, y - height/2), width, height,
                                       boxstyle="round,pad=1", facecolor=color, edgecolor='0.3')
        ax.add_patch(rect)
        
        # Text
        ax.text(x_center, y, name, ha='center', va='center', fontweight='bold')
        ax.text(x_center + width/2 + 2, y, shape, ha='left', va='center', fontsize=8, family='monospace')
        ax.text(x_center - width/2 - 2, y, f"[{tier}]", ha='right', va='center', fontsize=8, color='0.4')
        
        # Arrow to next
        if i < len(blocks) - 1:
            arrow = patches.FancyArrowPatch((x_center, y - height/2 - 1), (x_center, y - step + height/2 + 1),
                                             arrowstyle='-|>', mutation_scale=10, color='0.5')
            ax.add_patch(arrow)
        
        y -= step

    ax.text(50, 98, "TFT-EdgeRPM Modular Architecture & Tensor Flow", 
            ha='center', va='center', fontsize=12, fontweight='bold')

    # Save
    out_dir = Path("reports/figures")
    plt.savefig(out_dir / "fig02_tft.pdf")
    plt.savefig(out_dir / "fig02_tft.png")
    plt.close()

if __name__ == "__main__":
    draw_tft_detail()
