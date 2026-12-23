from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# Data: edit these sets to update the study labels automatically.
static = {
    'Panda (2016)', 'Hübotter (2021)', 'Kamata (2022)',
    'Castagnetti (2023)', 'Zhan (2024)', 'Feng (2026)'  # , 'Yue (2024)'
}
temporal = {'Zhang (2025)', 'Walters (2026)', 'Fan (2025)'}  # , 'Baronig (2025)'
real_values = {
    'Kamata (2022)', 'Castagnetti (2023)', 'Zhan (2024)',
    'Feng (2026)', 'Fan (2025)'  # , 'Baronig (2025)'
}
coded_spikes = {'Panda (2016)', 'Hübotter (2021)', 'Zhang (2025)'  # , 'Yue (2024)'
                }
native_spikes = {'Walters (2026)'}

row_sets = {'Static': static, 'Temporal': temporal}
column_sets = {
    'Real Values': real_values,
    'Coded Spikes': coded_spikes,
    'Native Spikes': native_spikes,
}

plt.rcParams['font.family'] = ['Times New Roman', 'Tinos', 'Liberation Serif']
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 42

fig, ax = plt.subplots(figsize=(12, 6.6), facecolor='white')
ax.set_facecolor('white')

# Every outline overhangs the corresponding perpendicular region
# by exactly OVERHANG in both x and y directions.
OVERHANG = 0.15
COL_WIDTH = 2.60
ROW_HEIGHT = 2.30
col_left = {'Real Values': 0.8, 'Coded Spikes': 4.0, 'Native Spikes': 7.2}
row_bottom = {'Temporal': 1.1, 'Static': 4.0}
col_right = {name: x + COL_WIDTH for name, x in col_left.items()}
row_top = {name: y + ROW_HEIGHT for name, y in row_bottom.items()}


def add_box(x, y, width, height, edge, fill, alpha=0.22):
    ax.add_patch(FancyBboxPatch(
        (x, y), width, height,
        boxstyle='round,pad=0.00,rounding_size=0.08',
        linewidth=2.2,
        edgecolor=edge,
        facecolor=fill,
        alpha=alpha,
        zorder=2,
    ))


# Red and green cover both Static and Temporal rows.
for col, edge, fill in (
    ('Real Values', '#d62728', '#f4a6a6'),
    ('Coded Spikes', '#2e8b57', '#a8ddb5'),
):
    add_box(col_left[col], row_bottom['Temporal'] - OVERHANG,
            COL_WIDTH, row_top['Static'] - row_bottom['Temporal'] + 2 * OVERHANG,
            edge, fill)

# Blue covers Temporal only, with the SAME overhang above and below.
add_box(col_left['Native Spikes'], row_bottom['Temporal'] - OVERHANG,
        COL_WIDTH, ROW_HEIGHT + 2 * OVERHANG,
        '#1f4e79', '#a9c4eb')

# Yellow spans precisely the first two columns, plus matching overhangs.
add_box(col_left['Real Values'] - OVERHANG, row_bottom['Static'],
        col_right['Coded Spikes'] - col_left['Real Values'] + 2 * OVERHANG,
        ROW_HEIGHT, '#f0b400', '#f8e58c')

# Purple spans all three columns, plus matching overhangs.
add_box(col_left['Real Values'] - OVERHANG, row_bottom['Temporal'],
        col_right['Native Spikes'] - col_left['Real Values'] + 2 * OVERHANG,
        ROW_HEIGHT, '#6a1b6a', '#d9b3d9')

col_center = {name: x + COL_WIDTH / 2 for name, x in col_left.items()}
row_center = {name: y + ROW_HEIGHT / 2 for name, y in row_bottom.items()}

for col, x in col_center.items():
    ax.text(x, row_top['Static'] + OVERHANG + 0.22, col,
            ha='center', va='bottom', fontsize=18, zorder=5)

# Right-align these labels so neither can cross into the rectangles.
for row, y in row_center.items():
    ax.text(col_left['Real Values'] - OVERHANG - 0.22, y, row,
            ha='right', va='center', fontsize=18, zorder=5)

for row, row_items in row_sets.items():
    for col, col_items in column_sets.items():
        studies = sorted(row_items & col_items)
        if studies:
            ax.text(col_center[col], row_center[row], '\n'.join(studies),
                    ha='center', va='center', fontsize=16.5,
                    linespacing=1.28, color='#202020', zorder=10)

ax.text((col_center['Real Values'] + col_center['Native Spikes']) / 2,
        7.54, 'Input Value Type',
        ha='center', va='center', fontsize=26, fontweight='bold', color='#202020')
ax.text(-1.50, (row_center['Static'] + row_center['Temporal']) / 2,
        'Input Type', ha='center', va='center', rotation=90,
        fontsize=25, fontweight='bold', color='#202020')

# Cropped tightly while preserving true x/y proportions.
ax.set_xlim(-2.05, 10.33)
ax.set_ylim(0.64, 7.95)
ax.set_aspect('equal', adjustable='box')
ax.axis('off')
fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

outdir = Path('venns')
outdir.mkdir(parents=True, exist_ok=True)
options = dict(bbox_inches='tight', pad_inches=0.025, facecolor=fig.get_facecolor())
fig.savefig(outdir / 'grid_pattern_equal_overlap.png', dpi=600, **options)
fig.savefig(outdir / 'grid_pattern_equal_overlap.svg', **options)
fig.savefig(outdir / 'grid_pattern_equal_overlap.pdf', **options)
plt.show()
