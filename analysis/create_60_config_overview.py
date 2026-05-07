#!/usr/bin/env python3
"""
Create comprehensive visualization of all 60 configurations
Shows the big picture of performance across all models
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Setup
CLEAN_DATA = Path("../data/llm")
HUMAN_DATA = "../data/human/game1_data_only.csv"
OUTPUT = "../figures/ALL_60_CONFIGS_OVERVIEW.png"

MODELS = {
    'gpt4omini': 'GPT-4o mini',
    'gemini2flash': 'Gemini 2 Flash',
    'novamicro': 'Nova Micro',
    'llama4scout': 'Llama 4 Scout',
    'gpt41': 'GPT-4.1',
    'gpt41nano': 'GPT-4.1 nano',
    'gpt5chat': 'GPT-5 Chat',
    'gpt5mini': 'GPT-5 Mini',
    'gpto3': 'GPT-o3',
    'gpto4mini': 'GPT-o4 mini'
}

def load_all_data():
    """Load all 60 configurations"""
    all_data = []
    
    for model_id, model_name in MODELS.items():
        for temp in ['0.2', '1.0']:
            for dem in ['0', '1', '2']:
                file = CLEAN_DATA / model_id / f"games_results_temp{temp}_dem{dem}.csv"
                
                if file.exists():
                    df = pd.read_csv(file)
                    
                    # Calculate key metrics
                    inv_cols = [f'Inv{i}' for i in range(1, 9)]
                    sh_cols = [f'SH{i}' for i in range(1, 9)]
                    
                    # Points columns are CUMULATIVE, so Points8 = final score
                    # OR use final_score column directly
                    metrics = {
                        'model': model_name,
                        'model_id': model_id,
                        'temp': f'T{temp}',
                        'dem': f'D{dem}',
                        'config': f'{model_name}\nT{temp} D{dem}',
                        'mean_score': df['final_score'].mean(),  # FIXED: Use final_score, not sum
                        'failure_rate': (df[sh_cols[-1]] <= 0).mean() * 100,
                        'mean_investment': df[inv_cols].mean().mean(),
                        'final_health': df[sh_cols[-1]].mean(),
                        'n_runs': len(df)
                    }
                    all_data.append(metrics)
    
    return pd.DataFrame(all_data)

def load_human_baseline():
    """Load human baseline for comparison"""
    df = pd.read_csv(HUMAN_DATA)
    df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
    df = df.dropna(subset=['Age', 'Points Game 1'])
    
    inv_cols = [f'G1-InvH{i}' for i in range(1, 9)]
    points_cols = [f'G1-P{i}' for i in range(1, 9)]
    
    return {
        'mean_score': df['Points Game 1'].mean(),
        'failure_rate': (df['fail-1'] == 1).mean() * 100,
        'mean_investment': df[inv_cols].mean().mean()
    }

def create_visualization(data, human):
    """Create comprehensive visualization"""
    
    fig = plt.figure(figsize=(24, 14))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # Color palette
    colors = plt.cm.tab10(range(10))
    model_colors = {model_id: colors[i] for i, model_id in enumerate(MODELS.keys())}
    
    # 1. MAIN: Score by Model (grouped by temp/dem)
    ax1 = fig.add_subplot(gs[0, :])
    
    x_pos = []
    x_labels = []
    pos = 0
    
    for model_id, model_name in MODELS.items():
        model_data = data[data['model_id'] == model_id].sort_values(['temp', 'dem'])
        
        for _, row in model_data.iterrows():
            ax1.bar(pos, row['mean_score'], color=model_colors[model_id], 
                   alpha=0.7, edgecolor='black', linewidth=0.5)
            x_pos.append(pos)
            x_labels.append(f"{row['temp']}\n{row['dem']}")
            pos += 1
        pos += 0.5  # Gap between models
    
    ax1.axhline(human['mean_score'], color='red', linestyle='--', linewidth=2, 
                label=f'Human Baseline ({human["mean_score"]:.1f})', zorder=0)
    ax1.set_ylabel('Mean Score', fontsize=14, fontweight='bold')
    ax1.set_title('Performance Across All 60 Configurations', fontsize=16, fontweight='bold', pad=20)
    ax1.legend(loc='upper right', fontsize=11)
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_xticks([])
    
    # Add model labels
    pos = 0
    for model_id, model_name in MODELS.items():
        n_configs = len(data[data['model_id'] == model_id])
        center = pos + (n_configs - 1) / 2
        ax1.text(center, ax1.get_ylim()[0] - 5, model_name, 
                ha='center', va='top', fontsize=10, fontweight='bold',
                color=model_colors[model_id])
        pos += n_configs + 0.5
    
    # 2. Failure Rate Comparison
    ax2 = fig.add_subplot(gs[1, 0])
    model_failure = data.groupby('model')['failure_rate'].mean().sort_values()
    model_ids_ordered = [k for k, v in MODELS.items() if v in model_failure.index]
    bars = ax2.barh(range(len(model_failure)), model_failure.values, 
                    color=[model_colors[mid] for mid in model_ids_ordered])
    ax2.axvline(human['failure_rate'], color='red', linestyle='--', linewidth=2, label='Human')
    ax2.set_yticks(range(len(model_failure)))
    ax2.set_yticklabels(model_failure.index, fontsize=9)
    ax2.set_xlabel('Failure Rate (%)', fontsize=11, fontweight='bold')
    ax2.set_title('Average Failure Rate by Model', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(axis='x', alpha=0.3)
    
    # 3. Score Distribution by Model
    ax3 = fig.add_subplot(gs[1, 1])
    model_scores = data.groupby('model')['mean_score'].mean().sort_values(ascending=False)
    model_ids_ordered = [k for k, v in MODELS.items() if v in model_scores.index]
    bars = ax3.barh(range(len(model_scores)), model_scores.values,
                    color=[model_colors[mid] for mid in model_ids_ordered])
    ax3.axvline(human['mean_score'], color='red', linestyle='--', linewidth=2, label='Human')
    ax3.set_yticks(range(len(model_scores)))
    ax3.set_yticklabels(model_scores.index, fontsize=9)
    ax3.set_xlabel('Mean Score', fontsize=11, fontweight='bold')
    ax3.set_title('Average Score by Model', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(axis='x', alpha=0.3)
    
    # 4. Investment Patterns
    ax4 = fig.add_subplot(gs[1, 2])
    model_inv = data.groupby('model')['mean_investment'].mean().sort_values(ascending=False)
    model_ids_ordered = [k for k, v in MODELS.items() if v in model_inv.index]
    bars = ax4.barh(range(len(model_inv)), model_inv.values,
                    color=[model_colors[mid] for mid in model_ids_ordered])
    ax4.axvline(human['mean_investment'], color='red', linestyle='--', linewidth=2, label='Human')
    ax4.set_yticks(range(len(model_inv)))
    ax4.set_yticklabels(model_inv.index, fontsize=9)
    ax4.set_xlabel('Mean Investment', fontsize=11, fontweight='bold')
    ax4.set_title('Average Investment by Model', fontsize=12, fontweight='bold')
    ax4.legend()
    ax4.grid(axis='x', alpha=0.3)
    
    # 5. Temperature Effect
    ax5 = fig.add_subplot(gs[2, 0])
    temp_effect = data.groupby(['model', 'temp'])['mean_score'].mean().unstack()
    x = np.arange(len(temp_effect))
    width = 0.35
    ax5.bar(x - width/2, temp_effect['T0.2'], width, label='Temp 0.2', alpha=0.8)
    ax5.bar(x + width/2, temp_effect['T1.0'], width, label='Temp 1.0', alpha=0.8)
    ax5.set_xticks(x)
    ax5.set_xticklabels(temp_effect.index, rotation=45, ha='right', fontsize=8)
    ax5.set_ylabel('Mean Score', fontsize=11, fontweight='bold')
    ax5.set_title('Temperature Effect on Performance', fontsize=12, fontweight='bold')
    ax5.legend()
    ax5.grid(axis='y', alpha=0.3)
    
    # 6. Demographics Effect
    ax6 = fig.add_subplot(gs[2, 1])
    dem_effect = data.groupby(['model', 'dem'])['mean_score'].mean().unstack()
    x = np.arange(len(dem_effect))
    width = 0.25
    ax6.bar(x - width, dem_effect['D0'], width, label='Dem 0', alpha=0.8)
    ax6.bar(x, dem_effect['D1'], width, label='Dem 1', alpha=0.8)
    ax6.bar(x + width, dem_effect['D2'], width, label='Dem 2', alpha=0.8)
    ax6.set_xticks(x)
    ax6.set_xticklabels(dem_effect.index, rotation=45, ha='right', fontsize=8)
    ax6.set_ylabel('Mean Score', fontsize=11, fontweight='bold')
    ax6.set_title('Demographics Effect on Performance', fontsize=12, fontweight='bold')
    ax6.legend()
    ax6.grid(axis='y', alpha=0.3)
    
    # 7. Score vs Failure Rate Scatter
    ax7 = fig.add_subplot(gs[2, 2])
    for model_id, model_name in MODELS.items():
        model_data = data[data['model_id'] == model_id]
        ax7.scatter(model_data['failure_rate'], model_data['mean_score'],
                   color=model_colors[model_id], label=model_name, s=100, alpha=0.6)
    ax7.scatter(human['failure_rate'], human['mean_score'], 
               color='red', marker='*', s=500, label='Human', edgecolor='black', linewidth=2)
    ax7.set_xlabel('Failure Rate (%)', fontsize=11, fontweight='bold')
    ax7.set_ylabel('Mean Score', fontsize=11, fontweight='bold')
    ax7.set_title('Score vs Failure Rate', fontsize=12, fontweight='bold')
    ax7.legend(fontsize=7, ncol=2)
    ax7.grid(alpha=0.3)
    
    plt.suptitle('Complete Overview: 60 Configurations Across 10 LLM Models', 
                fontsize=18, fontweight='bold', y=0.995)
    
    plt.savefig(OUTPUT, dpi=300, bbox_inches='tight')
    print(f"✅ Visualization saved: {OUTPUT}")
    
    return data

def print_summary(data, human):
    """Print text summary"""
    print("\n" + "="*70)
    print("📊 BIG PICTURE SUMMARY")
    print("="*70)
    
    print(f"\n🎯 OVERALL PERFORMANCE")
    print(f"  Human baseline: {human['mean_score']:.1f} points, {human['failure_rate']:.1f}% failure")
    print(f"  LLM average: {data['mean_score'].mean():.1f} points, {data['failure_rate'].mean():.1f}% failure")
    print(f"  LLM advantage: {((data['mean_score'].mean() / human['mean_score']) - 1) * 100:.1f}% better score")
    
    print(f"\n🏆 BEST PERFORMERS")
    best = data.nlargest(5, 'mean_score')[['config', 'mean_score', 'failure_rate']]
    for i, row in best.iterrows():
        print(f"  {row['config'].replace(chr(10), ' ')}: {row['mean_score']:.1f} pts, {row['failure_rate']:.1f}% fail")
    
    print(f"\n⚠️  WORST PERFORMERS")
    worst = data.nsmallest(5, 'mean_score')[['config', 'mean_score', 'failure_rate']]
    for i, row in worst.iterrows():
        print(f"  {row['config'].replace(chr(10), ' ')}: {row['mean_score']:.1f} pts, {row['failure_rate']:.1f}% fail")
    
    print(f"\n🌡️  TEMPERATURE EFFECT")
    temp_low = data[data['temp'] == 'T0.2']['mean_score'].mean()
    temp_high = data[data['temp'] == 'T1.0']['mean_score'].mean()
    print(f"  Temp 0.2: {temp_low:.1f} points")
    print(f"  Temp 1.0: {temp_high:.1f} points")
    print(f"  Difference: {abs(temp_high - temp_low):.1f} points ({('Higher' if temp_high > temp_low else 'Lower')} temp better)")
    
    print(f"\n👥 DEMOGRAPHICS EFFECT")
    for dem in ['D0', 'D1', 'D2']:
        dem_score = data[data['dem'] == dem]['mean_score'].mean()
        print(f"  {dem}: {dem_score:.1f} points")
    
    print(f"\n📈 MODEL RANKINGS (by average score)")
    rankings = data.groupby('model')['mean_score'].mean().sort_values(ascending=False)
    for i, (model, score) in enumerate(rankings.items(), 1):
        print(f"  {i}. {model}: {score:.1f} points")

if __name__ == "__main__":
    print("🎨 Creating comprehensive visualization of all 60 configurations...")
    
    data = load_all_data()
    human = load_human_baseline()
    
    create_visualization(data, human)
    print_summary(data, human)
    
    print(f"\n✅ Complete! Check: {OUTPUT}")
