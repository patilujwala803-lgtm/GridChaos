import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(1, 1, figsize=(14, 18))
ax.set_xlim(0, 14)
ax.set_ylim(0, 18)
ax.axis('off')
fig.patch.set_facecolor('#F8F9FC')

# Title
ax.text(7, 17.3, 'CHRONOS - Pandemic Response Flight Simulator',
        ha='center', va='center', fontsize=16, fontweight='bold', color='#1A1A2E')
ax.text(7, 16.9, 'AMD Developer Hackathon ACT II - Track 3',
        ha='center', va='center', fontsize=11, color='#8892A4')

# Data sources at top
sources = ['WHO RSS', 'CDC FluView', 'NWSS\nWastewater', 'OpenSky\nFlights']
source_colors = ['#E8F4FD', '#E8F4FD', '#E8F4FD', '#E8F4FD']
source_x = [2, 4.5, 7, 9.5]
for i, (src, col, x) in enumerate(zip(sources, source_colors, source_x)):
    box = FancyBboxPatch((x-0.9, 15.8), 1.8, 0.8,
                          boxstyle='round,pad=0.1',
                          facecolor=col, edgecolor='#B0C4DE', linewidth=1.5)
    ax.add_patch(box)
    ax.text(x, 16.2, src, ha='center', va='center',
            fontsize=8.5, color='#3D4456', fontweight='500')

# Arrow from sources to Agent 1
ax.annotate('', xy=(7, 15.2), xytext=(7, 15.7),
            arrowprops=dict(arrowstyle='->', color='#8892A4', lw=1.5))

# Agent boxes
agents = [
    ('1. Sentinel Agent',      'WHO RSS / CDC / Wastewater surveillance',    '#4A90D9', '#EBF4FF', 14.4),
    ('2. Phylogenetic Agent',  'R0 / Fatality Rate / Immune Escape',          '#7B68EE', '#F0EEFF', 12.6),
    ('3. Mobility Agent',      'City-to-City Flight Network Graph',           '#20B2AA', '#E6F7F7', 10.8),
    ('4. Simulation Agent',    '10,000 Parallel SEIR Simulations',            '#E63946', '#FFF0F1',  9.0),
    ('5. Policy Optimizer',    'Optimal Intervention Timing + Pareto Sweep',  '#2D9E6B', '#E8F8F2',  7.2),
]

for name, subtitle, border_color, bg_color, y in agents:
    is_gpu = '4.' in name
    lw = 3 if is_gpu else 1.5
    box = FancyBboxPatch((2.5, y - 0.65), 9, 1.1,
                          boxstyle='round,pad=0.15',
                          facecolor=bg_color,
                          edgecolor=border_color,
                          linewidth=lw)
    ax.add_patch(box)
    ax.text(7, y + 0.1, name, ha='center', va='center',
            fontsize=12, fontweight='bold', color='#1A1A2E')
    ax.text(7, y - 0.28, subtitle, ha='center', va='center',
            fontsize=9, color='#5C6478')

# Gold AMD box next to Agent 4
amd_box = FancyBboxPatch((11.8, 8.35), 2.0, 1.3,
                           boxstyle='round,pad=0.15',
                           facecolor='#FFF8E7',
                           edgecolor='#FFB347',
                           linewidth=2.5,
                           linestyle='--')
ax.add_patch(amd_box)
ax.text(12.8, 9.2, 'AMD', ha='center', va='center',
        fontsize=9, fontweight='bold', color='#E67E00')
ax.text(12.8, 8.9, 'MI300X', ha='center', va='center',
        fontsize=9, fontweight='bold', color='#E67E00')
ax.text(12.8, 8.6, '192GB HBM3', ha='center', va='center',
        fontsize=7.5, color='#8B6914')
ax.text(12.8, 8.4, '322x Speedup', ha='center', va='center',
        fontsize=7.5, color='#8B6914')

# Arrow from Agent 4 to AMD box
ax.annotate('', xy=(11.8, 9.0), xytext=(11.5, 9.0),
            arrowprops=dict(arrowstyle='->', color='#FFB347', lw=2))

# Arrows between agents
arrow_y_positions = [13.75, 11.95, 10.15, 8.35]
for y in arrow_y_positions:
    ax.annotate('', xy=(7, y - 0.0), xytext=(7, y + 0.55),
                arrowprops=dict(arrowstyle='->', color='#8892A4', lw=1.5))

# Dashboard box at bottom
dash_box = FancyBboxPatch((1.5, 5.4), 11, 1.2,
                           boxstyle='round,pad=0.15',
                           facecolor='#1A1A2E',
                           edgecolor='#E63946',
                           linewidth=2)
ax.add_patch(dash_box)
ax.text(7, 6.15, 'CHRONOS Dashboard', ha='center', va='center',
        fontsize=13, fontweight='bold', color='#FFFFFF')
ax.text(7, 5.75, 'Streamlit + Plotly  |  Counterfactual Policy Comparison  |  Live Demo',
        ha='center', va='center', fontsize=9, color='#8892A4')

# Arrow from Policy Optimizer to Dashboard
ax.annotate('', xy=(7, 6.6), xytext=(7, 6.55),
            arrowprops=dict(arrowstyle='->', color='#8892A4', lw=1.5))

# Results boxes at bottom
results = [
    ('COVID-19\nDay 0: 176 deaths\nDay 90: 6,499 deaths\nLives saved: 6,323', 3.5),
    ('EBOLA\nDay 0: 4,410 deaths\nDay 90: 153,289 deaths\nLives saved: 148,879', 10.5),
]
for text, x in results:
    rbox = FancyBboxPatch((x - 2.2, 3.2), 4.4, 1.9,
                           boxstyle='round,pad=0.15',
                           facecolor='#FFFFFF',
                           edgecolor='#E8EAF0',
                           linewidth=1.5)
    ax.add_patch(rbox)
    ax.text(x, 4.15, text, ha='center', va='center',
            fontsize=8.5, color='#3D4456', linespacing=1.6)

# Label above results
ax.text(7, 5.15, 'Counterfactual Simulation Results',
        ha='center', va='center', fontsize=9,
        color='#8892A4', style='italic')

# Arrow from dashboard to results
ax.annotate('', xy=(7, 5.1), xytext=(7, 5.4),
            arrowprops=dict(arrowstyle='->', color='#8892A4', lw=1.5))

plt.tight_layout()
plt.savefig('architecture.png', dpi=300, bbox_inches='tight',
            facecolor='#F8F9FC')
plt.savefig('architecture_diagram.png', dpi=300, bbox_inches='tight',
            facecolor='#F8F9FC')
print('architecture.png saved successfully')
