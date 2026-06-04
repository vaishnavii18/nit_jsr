# plot_results.py
import json
import matplotlib.pyplot as plt
import numpy as np
import os

RESULTS_DIR = 'results'
FIGURES_DIR = 'figures'
os.makedirs(FIGURES_DIR, exist_ok=True)

datasets = ['FashionMNIST']
modes = ['FedAvg', 'Trust-FedAvg']

# ==================== MAIN COMPARISON FIGURE ====================
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle('FedBench Trust-FL: FedAvg vs Trust-FedAvg (FashionMNIST)', 
             fontsize=16, fontweight='bold')

metrics = [
    ('global_acc', 'Accuracy'),
    ('global_loss', 'Loss'),
    ('total_time', 'Time per Round (s)'),
    ('avg_cpu', 'Avg CPU (%)'),
    ('avg_ram', 'Avg RAM (MB)'),
    ('comm_overhead', 'Comm Overhead')
]

for col, (metric, ylabel) in enumerate(metrics):
    # Correct indexing for 2x3 grid
    row = 0 if col < 3 else 1
    c = col if col < 3 else col - 3
    ax = axes[row][c]
    
    for mode, color in zip(modes, ['blue', 'red']):
        filepath = f'{RESULTS_DIR}/{mode}_{datasets[0]}.json'
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            ax.plot(data['round'], data[metric], 
                   label=mode, color=color, linewidth=2.5, 
                   marker='o', markersize=5, alpha=0.9)
    
    ax.set_title(f'{ylabel}', fontsize=13, fontweight='bold')
    ax.set_xlabel('Communication Round', fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(f'{FIGURES_DIR}/fig1_main_comparison.png', dpi=250, bbox_inches='tight')
print("✅ Saved: fig1_main_comparison.png")

# ==================== SYSTEM METRICS FIGURE ====================
fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5))
fig2.suptitle('System Performance Metrics (FashionMNIST)', fontsize=14, fontweight='bold')

system_metrics = [
    ('avg_cpu', 'CPU Usage (%)'),
    ('avg_ram', 'RAM Usage (MB)'),
    ('comm_overhead', 'Communication Overhead')
]

for col, (metric, ylabel) in enumerate(system_metrics):
    ax = axes2[col]
    for mode, color in zip(modes, ['blue', 'red']):
        filepath = f'{RESULTS_DIR}/{mode}_FashionMNIST.json'
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                data = json.load(f)
            ax.plot(data['round'], data[metric], 
                   label=mode, color=color, linewidth=2.5, marker='s')
    
    ax.set_title(ylabel, fontweight='bold')
    ax.set_xlabel('Round')
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{FIGURES_DIR}/fig2_system_metrics.png', dpi=250, bbox_inches='tight')
print("✅ Saved: fig2_system_metrics.png")

print("\n🎉 All graphs generated successfully in the 'figures' folder!")
plt.show()