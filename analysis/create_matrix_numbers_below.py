#!/usr/bin/env python3
"""
6×10 matrix with numbers BELOW bars to reduce horizontal spacing
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

CLEAN_DATA = Path("../data/llm")
HUMAN_DATA = "../data/human/game1_data_only.csv"
OUTPUT = "../figures/matrix_numbers_below.png"

MODELS = [
    ('gpto3', 'GPT\no3'),
    ('gpto4mini', 'GPT\no4 mini'),
    ('gpt5mini', 'GPT\n5 Mini'),
    ('gpt4omini', 'GPT\n4o mini'),
    ('gpt5chat', 'GPT\n5 Chat'),
    ('gpt41', 'GPT\n4.1'),
    ('gpt41nano', 'GPT\n4.1 nano'),
    ('gemini2flash', 'Gemini\n 2 Flash'),
    ('llama4scout', 'Llama\n 4 Scout'),
    ('novamicro', 'Nova\nMicro'),
]

CONFIGS = [
    ('0', '0.2', 'Temp=0.2'),
    ('0', '1.0', 'Temp=1.0'),
    ('1', '0.2', 'Temp=0.2'),
    ('1', '1.0', 'Temp=1.0'),
    ('2', '0.2', 'Temp=0.2'),
    ('2', '1.0', 'Temp=1.0'),
]

def load_data():
    human_df = pd.read_csv(HUMAN_DATA)
    baseline = human_df['Points Game 1'].mean()
    
    matrix = np.zeros((len(CONFIGS), len(MODELS)))
    
    for row_idx, (dem, temp, _) in enumerate(CONFIGS):
        for col_idx, (model_id, _) in enumerate(MODELS):
            file = CLEAN_DATA / model_id / f"games_results_temp{temp}_dem{dem}.csv"
            if file.exists():
                df = pd.read_csv(file)
                matrix[row_idx, col_idx] = df['final_score'].mean() - baseline
    
    return matrix, baseline

def create_matrix_plot(matrix, baseline):
    fig, axes = plt.subplots(6, 11, figsize=(16, 6), 
                            gridspec_kw={'hspace': 0.02, 'wspace': 0, 'width_ratios': [0.6] + [1]*10})
    
    # Use actual data range instead of symmetric
    min_val = matrix.min()
    max_val = matrix.max()
    
    for row in range(6):
        for col in range(11):
            ax = axes[row, col]

            if col == 0:
                ax.axis('off')
                continue

            model_idx = col - 1
            diff = matrix[row, model_idx]
            color = '#2ca02c' if diff > 0 else '#d62728'
            
            ax.barh(0, diff, height=0.4, color=color, alpha=0.85, edgecolor='none')
            ax.axvline(0, color='black', linewidth=0.8, alpha=0.5)
            
            ax.set_xlim(min_val * 1.05, max_val * 1.05)
            ax.set_ylim(-0.32, 0.3)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            ax.spines['left'].set_visible(False)
            
            # Number BELOW each bar (centered under the bar itself)
            ax.text(diff/2, -0.24, f'{diff:+.1f}',
                   ha='center', va='top', fontsize=6.5, fontweight='bold')
            
            if row == 0:
                ax.set_title(MODELS[col - 1][1], fontsize=8.5, fontweight='bold', rotation=90, pad=10)
            
            if col == 1:
                ax.text(min_val * 1.05, 0, CONFIGS[row][2],
                    ha='right', va='center', fontsize=8.5, fontweight='normal')
    
    for split_row in [1, 3]:
        y = axes[split_row, 0].get_position().y0
        fig.add_artist(
            plt.Line2D([0.05, 0.98], [y, y], transform=fig.transFigure,
                      color='black', linewidth=1.0, alpha=0.6)
        )

    demographic_labels = ['No extra data', 'Demographics', 'Demographics +\n social preferences']
    for row_idx, label in zip([0, 2, 4], demographic_labels):
        ax = axes[row_idx, 0]
        ax.text(-0.5, -0.15, label, ha='center', va='center', rotation=90,
               fontsize=10, fontweight='bold', transform=ax.transAxes)

    fig.text(0.5, 0.01, f'Difference from human baseline ({baseline:.1f} points) | Green = better | Red = worse',
            ha='center', fontsize=9, style='italic')
    
    fig.suptitle('Model Performance Relative to Human Baseline: 6 Configurations × 10 Models',
                fontsize=12, fontweight='bold', y=1.08)
    
    plt.savefig(OUTPUT, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Saved: {OUTPUT}")

if __name__ == "__main__":
    matrix, baseline = load_data()
    create_matrix_plot(matrix, baseline)
