import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def plot_node_radar():
    plt.style.use('reports/figures/style/style.mplstyle')
    
    # 5 Axes
    labels = ['Data Size', 'Comm Cost', 'Local Acc', 'Contribution', 'Latency Match']
    num_vars = len(labels)
    
    # Compute angle for each axis
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1] # Close the circle
    
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    
    # Generate 10 nodes with heterogeneous profiles
    np.random.seed(42)
    for i in range(10):
        # Base profile + noise
        # Nodes that have more data/acc and less cost get higher contribution
        data_size = np.random.uniform(0.3, 0.9)
        comm_cost = np.random.uniform(0.1, 0.6)
        local_acc = np.random.uniform(0.7, 0.95)
        latency = np.random.uniform(0.5, 1.0)
        
        contribution = (data_size * local_acc) / (comm_cost + 0.1)
        # Normalize contribution to [0, 1] for the plot
        contribution = min(0.9, contribution / 5.0)
        
        values = [data_size, 1-comm_cost, local_acc, contribution, latency]
        values += values[:1]
        
        ax.plot(angles, values, linewidth=1, label=f'Node {i+1}')
        ax.fill(angles, values, alpha=0.05)

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    
    ax.set_yticklabels([])
    ax.set_title("Fairness Analysis: Edge Node Contribution Radar", pad=20, fontweight='bold')
    # ax.legend(bbox_to_anchor=(1.3, 1), loc='upper right', fontsize=8)

    plt.savefig('reports/figures/fig16_node_radar.pdf')
    plt.savefig('reports/figures/fig16_node_radar.png')
    plt.close()

if __name__ == "__main__":
    plot_node_radar()
