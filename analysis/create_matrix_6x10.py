#!/usr/bin/env python3
"""
6×10 matrix of bars showing model performance vs human baseline
Rows = configurations, Columns = models
Color = green (better) or red (worse) than human
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Paths
CLEAN_DATA = Path("../data/llm")
HUMAN_DATA = "../data/human/game1_data_only.csv"
OUTPUT = "../figures/matrix_6x10.png"

# Models in order
MODELS = [
    ('gpto3', 'GPT\no3'),
    ('gpto4mini', 'GPT\no4 mini'),
    ('gpt5mini', 'GPT\n5 Mini'),
    ('gpt4omini', 'GPT\n4o mini'),
    ('gemini2flash', 'Gemini\n 2 Flash'),
    ('gpt5chat', 'GPT\n5 Chat'),
    ('gpt41', 'GPT\n4.1'),
    ('novamicro', 'Nova\nMicro'),
    ('llama4scout', 'Llama\n 4 Scout'),
    ('gpt41nano', 'GPT\n4.1 nano'),
]

# Configurations in order (d, t)
CONFIGS = [
    ('0', '0.2', 'Temp=0.2'),
    ('0', '1.0', 'Temp=1.0'),
    ('1', '0.2', 'Temp=0.2'),
    ('1', '1.0', 'Temp=1.0'),
    ('2', '0.2', 'Temp=0.2'),
    ('2', '1.0', 'Temp=1.0'),
]

def load_data():
    """Load all data and compute relative scores"""
    
    # Load human baseline
    human_df = pd.read_csv(HUMAN_DATA)
    baseline = human_df['Points Game 1'].mean()
    
    # Create matrix: rows=configs, cols=models
    matrix = np.zeros((len(CONFIGS), len(MODELS)))
    
    for row_idx, (dem, temp, _) in enumerate(CONFIGS):
        for col_idx, (model_id, _) in enumerate(MODELS):
            file = CLEAN_DATA / model_id / f"games_results_temp{temp}_dem{dem}.csv"
            
            if file.exists():
                df = pd.read_csv(file)
                score = df['final_score'].mean()
                # Store DIFFERENCE from baseline
                matrix[row_idx, col_idx] = score - baseline
    
    return matrix, baseline

def create_matrix_plot(matrix, baseline):
    """Create 6×10 matrix of horizontal bars"""
    
    fig, axes = plt.subplots(6, 11, figsize=(16, 6), 
                            gridspec_kw={'hspace': 0.05, 'wspace': 0.25, 'width_ratios': [0.6] + [1]*10})
    
    # Global scale (symmetric around 0)
    vmax = np.abs(matrix).max()
    
    # Plot each cell
    for row in range(6):
        for col in range(11):
            ax = axes[row, col]

            # Column 0: text only
            if col == 0:
                ax.axis('off')
                continue

            # Columns 1–10: models
            model_idx = col - 1
            diff = matrix[row, model_idx]

            color = '#2ca02c' if diff > 0 else '#d62728'  # green or red
            
            # Horizontal bar (thinner)
            ax.barh(0, diff, height=0.4, color=color, alpha=0.85, edgecolor='none')
            
            # Baseline reference line at 0
            ax.axvline(0, color='black', linewidth=0.8, alpha=0.5)
            
            # Styling
            ax.set_xlim(-vmax * 1.1, vmax * 1.1)
            ax.set_ylim(-0.3, 0.3)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            ax.spines['left'].set_visible(False)
            
            # Add value with one decimal
            if diff > 0:
                ax.text(diff + vmax * 0.05, 0, f'{diff:+.1f}',
                       ha='left', va='center', fontsize=6.5, fontweight='bold')
            else:
                ax.text(diff - vmax * 0.05, 0, f'{diff:+.1f}',
                       ha='right', va='center', fontsize=6.5, fontweight='bold')
            
            # Column labels (top row only)
            if row == 0:
                ax.set_title(MODELS[col - 1][1], fontsize=8.5, fontweight='bold', rotation=90, pad=10)
            
            # Row labels (first column only)
            if col == 1:
                ax.text(-vmax * 1, 0, CONFIGS[row][2],
                    ha='right', va='center', fontsize=8.5, fontweight='normal')
    
    # --- Horizontal separators every two rows ---
    for split_row in [1, 3]:
        # Get bottom of the row to separate
        y = axes[split_row, 0].get_position().y0
        fig.add_artist(
            plt.Line2D(
                [0.05, 0.98],  # from left to right of figure
                [y, y],
                transform=fig.transFigure,
                color='black',
                linewidth=1.0,
                alpha=0.6
            )
        )

    # --- Demographic context labels ABOVE temperature labels ---
    demographic_labels = [
        'No extra data',
        'Demographics',
        'Demographics +\n social preferences'
    ]

    for row_idx, label in zip([0, 2, 4], demographic_labels):
       ax = axes[row_idx, 0]

       ax.text(
           -0.5,   # slightly left of the axis
           -0.15,    # ABOVE the axis (relative coordinates)
           label,
           ha='center',
           va='center',
           rotation=90,
           fontsize=10,
           fontweight='bold',
           transform=ax.transAxes,
          # clip_on=False
       )
    

   #     fig.text(
   #         0.02, y_center, label,
   #         ha='right', va='center',
   #         fontsize=9.5,
     #       fontweight='bold'
    #    )

    # Add baseline reference
    fig.text(0.5, 0.01, f'Difference from human baseline ({baseline:.1f} points) | Green = better | Red = worse',
            ha='center', fontsize=9, style='italic')
    
    # Title
    fig.suptitle('Model Performance Relative to Human Baseline: 6 Configurations × 10 Models',
                fontsize=12, fontweight='bold', y=1.08)
    
    plt.savefig(OUTPUT, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Saved: {OUTPUT}")

def print_summary(matrix, baseline):
    """Print summary"""
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Human baseline: {baseline:.1f} points")
    print(f"\nModels better than human (green): {(matrix > 0).sum()} / {matrix.size} cells")
    print(f"Models worse than human (red): {(matrix < 0).sum()} / {matrix.size} cells")
    
    print(f"\nBest relative scores:")
    flat_idx = np.argsort(matrix.flatten())[::-1][:5]
    for idx in flat_idx:
        row, col = divmod(idx, len(MODELS))
        print(f"  {MODELS[col][1]:20s} {CONFIGS[row][2]:15s} {matrix[row, col]:+.1f}")

if __name__ == "__main__":
    print("Creating 6×10 matrix visualization...")
    matrix, baseline = load_data()
    create_matrix_plot(matrix, baseline)
    print_summary(matrix, baseline)
