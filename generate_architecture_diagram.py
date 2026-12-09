"""
Architecture Diagram Generator
Creates a system architecture diagram for the project report.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
fig, ax = plt.subplots(figsize=(16, 10))
ax.set_xlim(0, 16)
ax.set_ylim(0, 10)
ax.axis('off')

# ──────────────────────────────────────────────
# Colors
# ──────────────────────────────────────────────
COLOR_FRONTEND = '#E3F2FD'
COLOR_BACKEND = '#FFF3E0'
COLOR_MODEL = '#E8F5E9'
COLOR_BORDER = '#1976D2'

# ──────────────────────────────────────────────
# Frontend Box
# ──────────────────────────────────────────────
frontend_box = FancyBboxPatch(
    (0.5, 6), 7, 3.5,
    boxstyle="round,pad=0.1",
    facecolor=COLOR_FRONTEND,
    edgecolor=COLOR_BORDER,
    linewidth=2
)
ax.add_patch(frontend_box)

ax.text(4, 9.2, 'Frontend', fontsize=16, fontweight='bold',
        ha='center', color=COLOR_BORDER)

ax.text(4, 8.5, 'HTML5 + CSS3 + JavaScript', fontsize=12,
        ha='center', style='italic')

# Frontend components
components_frontend = [
    (1.5, 7.5, '📤 Drag & Drop\nUpload'),
    (4, 7.5, '🎨 Color\nSelection'),
    (6.5, 7.5, '🖼️ Real-time\nPreview'),
]

for x, y, text in components_frontend:
    ax.text(x, y, text, fontsize=10, ha='center', va='center',
            bbox=dict(boxstyle='round', facecolor='white', edgecolor=COLOR_BORDER))

# ──────────────────────────────────────────────
# Backend Box
# ──────────────────────────────────────────────
backend_box = FancyBboxPatch(
    (8.5, 6), 7, 3.5,
    boxstyle="round,pad=0.1",
    facecolor=COLOR_BACKEND,
    edgecolor='#F57C00',
    linewidth=2
)
ax.add_patch(backend_box)

ax.text(12, 9.2, 'Backend', fontsize=16, fontweight='bold',
        ha='center', color='#F57C00')

ax.text(12, 8.5, 'FastAPI (Python)', fontsize=12,
        ha='center', style='italic')

# Backend components
components_backend = [
    (10, 7.5, 'POST /api/upload\nProcess Image'),
    (14, 7.5, 'GET /api/health\nStatus Check'),
]

for x, y, text in components_backend:
    ax.text(x, y, text, fontsize=10, ha='center', va='center',
            bbox=dict(boxstyle='round', facecolor='white', edgecolor='#F57C00'))

# ──────────────────────────────────────────────
# Model Box
# ──────────────────────────────────────────────
model_box = FancyBboxPatch(
    (0.5, 0.5), 15, 4.5,
    boxstyle="round,pad=0.1",
    facecolor=COLOR_MODEL,
    edgecolor='#388E3C',
    linewidth=2
)
ax.add_patch(model_box)

ax.text(8, 4.7, 'AI Model: U-Net with ResNet34 Backbone', fontsize=16,
        fontweight='bold', ha='center', color='#388E3C')

# Model architecture diagram
model_components = [
    (2, 3.5, 'Input\n3×512×512\nRGB Image'),
    (5, 3.5, 'Encoder\nResNet34\n(ImageNet)'),
    (8, 3.5, 'Bottleneck\nDoubleConv\n1024×16×16'),
    (11, 3.5, 'Decoder\nSkip Connections'),
    (14, 3.5, 'Output\n1×512×512\nMask'),
]

for x, y, text in model_components:
    ax.text(x, y, text, fontsize=9, ha='center', va='center',
            bbox=dict(boxstyle='round', facecolor='white', edgecolor='#388E3C', linewidth=1.5))

# Arrows between model components
for i in range(len(model_components) - 1):
    x1 = model_components[i][0] + 1.2
    x2 = model_components[i+1][0] - 1.2
    ax.annotate('', xy=(x2, 3.5), xytext=(x1, 3.5),
                arrowprops=dict(arrowstyle='->', color='#388E3C', lw=2))

# ──────────────────────────────────────────────
# Arrows between layers
# ──────────────────────────────────────────────
# Frontend to Backend
ax.annotate('', xy=(8.5, 7.75), xytext=(7.5, 7.75),
            arrowprops=dict(arrowstyle='->', color='gray', lw=2, linestyle='dashed'))
ax.text(8, 8.2, 'HTTP POST\n/api/upload', fontsize=9, ha='center',
        bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

# Backend to Model
ax.annotate('', xy=(12, 6), xytext=(12, 5.2),
            arrowprops=dict(arrowstyle='->', color='gray', lw=2, linestyle='dashed'))
ax.text(13, 5.5, 'PyTorch\nInference', fontsize=9, ha='center',
        bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

# ──────────────────────────────────────────────
# Title
# ──────────────────────────────────────────────
ax.text(8, 10.3, 'AI ID Photo Generator - System Architecture',
        fontsize=18, fontweight='bold', ha='center', color='black')

# ──────────────────────────────────────────────
# Legend
# ──────────────────────────────────────────────
legend_items = [
    (0.5, 0.2, COLOR_FRONTEND, 'Frontend (User Interface)'),
    (5, 0.2, COLOR_BACKEND, 'Backend (API Server)'),
    (9, 0.2, COLOR_MODEL, 'AI Model (Deep Learning)'),
]

for x, y, color, label in legend_items:
    rect = patches.Rectangle((x, y), 0.3, 0.3, facecolor=color, edgecolor='black')
    ax.add_patch(rect)
    ax.text(x + 0.4, y + 0.15, label, fontsize=9, va='center')

plt.tight_layout()
plt.savefig('architecture_diagram.png', dpi=150, bbox_inches='tight')
print("Architecture diagram saved to architecture_diagram.png")
