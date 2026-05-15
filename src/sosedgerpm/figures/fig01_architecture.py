import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

def draw_architecture():
    plt.style.use('reports/figures/style/style.mplstyle')
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    # Define Colors
    colors = {
        'end': '#FFE0B2',
        'near': '#C8E6C9',
        'far': '#BBDEFB',
        'cloud': '#E1BEE7'
    }

    # Helper for boxes
    def draw_box(x, y, w, h, color, text, subtext=""):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=2", 
                             facecolor=color, edgecolor='0.3', linewidth=1)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2 + 2, text, ha='center', va='center', fontweight='bold')
        if subtext:
            ax.text(x + w/2, y + h/2 - 3, subtext, ha='center', va='center', fontsize=8)

    # 1. End-Device Tier
    draw_box(5, 40, 15, 20, colors['end'], "IoMT Sensor", "ECG Leads")
    
    # 2. Near-Edge Tier (With TFT Engine)
    draw_box(32, 40, 18, 20, colors['near'], "Smartphone", "TFT Offloading Engine")
    
    # 3. Far-Edge Tier
    draw_box(58, 40, 15, 20, colors['far'], "Edge Server", "Regional Aggregator")
    
    # 4. Cloud Tier (FedEdgeCare)
    draw_box(82, 40, 14, 20, colors['cloud'], "Cloud", "FedEdgeCare")
    
    # 5. Clinical Dashboard
    draw_box(82, 10, 14, 15, "#FFEB3B", "Clinical", "Dashboard")

    # Connectors
    def draw_arrow(x1, y1, x2, y2, label, style='-|>', mutation=15):
        arrow = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, 
                                 mutation_scale=mutation, color='0.3', linewidth=1.5)
        ax.add_patch(arrow)
        if label:
            ax.text((x1+x2)/2, (y1+y2)/2 + 2, label, ha='center', va='bottom', fontsize=8, fontstyle='italic')

    draw_arrow(20, 50, 31, 50, "5G NR")
    draw_arrow(50, 50, 57, 50, "Wi-Fi 6")
    draw_arrow(73, 50, 81, 50, "LoRaWAN")
    draw_arrow(89, 40, 89, 25, "HTTPS")

    # Annotations
    ax.text(50, 95, "SOS-EdgeRPM: 3-Tier Hierarchical Offloading Architecture", 
            ha='center', va='center', fontsize=14, fontweight='bold')
    
    # Legend/Labeling for Tiers
    ax.text(12.5, 30, "Tier 1", ha='center', fontsize=10, color='0.4')
    ax.text(42.5, 30, "Tier 2", ha='center', fontsize=10, color='0.4')
    ax.text(72.5, 30, "Tier 3", ha='center', fontsize=10, color='0.4')

    # Save
    out_dir = Path("reports/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / "fig01_architecture.pdf")
    plt.savefig(out_dir / "fig01_architecture.png")
    plt.close()

if __name__ == "__main__":
    draw_architecture()
