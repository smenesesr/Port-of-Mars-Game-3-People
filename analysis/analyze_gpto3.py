#!/usr/bin/env python3
"""
Individual LLM Analysis - GPT-o3
Same structure as human analysis: performance, investment, learning, teammates, health
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import glob

# Paths
MODEL_DIR = "../data/llm/gpto3"
HUMAN_DATA = "../data/human/game1_data_only.csv"
OUTPUT_DIR = "../figures"

def load_model_data():
    """Load GPT-o3 data"""
    files = glob.glob(f"{MODEL_DIR}/games_results_*.csv")
    dfs = []
    for file in files:
        df = pd.read_csv(file)
        dfs.append(df)
    
    combined = pd.concat(dfs, ignore_index=True)
    print(f"📊 Loaded GPT-o3: {len(combined)} runs")
    return combined

def load_human_baseline():
    """Load human data for comparison"""
    df = pd.read_csv(HUMAN_DATA)
    invh_cols = [f'G1-InvH{i}' for i in range(1, 9)]
    sh_cols = [f'G1-SH{i}' for i in range(1, 9)]
    required_cols = ['Points Game 1', 'fail-1'] + invh_cols + sh_cols
    df_clean = df.dropna(subset=required_cols).copy()
    print(f"📊 Loaded Human: {len(df_clean)} participants")
    return df_clean

def analyze_performance(df_model, df_human):
    """Figure 1: Performance comparison"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Score distribution comparison
    ax1 = axes[0, 0]
    
    ax1.hist(df_human['Points Game 1'], bins=30, alpha=0.5, color='#2ecc71', 
            edgecolor='black', label='Human', density=True)
    ax1.hist(df_model['final_score'], bins=30, alpha=0.5, color='#3498db',
            edgecolor='black', label='GPT-o3', density=True)
    
    ax1.axvline(df_human['Points Game 1'].mean(), color='#2ecc71', linestyle='--', 
               linewidth=2, label=f'Human Mean: {df_human["Points Game 1"].mean():.1f}')
    ax1.axvline(df_model['final_score'].mean(), color='#3498db', linestyle='--',
               linewidth=2, label=f'GPT-o3 Mean: {df_model["final_score"].mean():.1f}')
    
    ax1.set_xlabel('Score', fontsize=12)
    ax1.set_ylabel('Density', fontsize=12)
    ax1.set_title('Score Distribution: GPT-o3 vs Human', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # 2. Failure rate comparison
    ax2 = axes[0, 1]
    
    human_fail = (df_human['fail-1'] == 1).mean() * 100
    model_fail = (df_model['final_score'] == 0).mean() * 100
    
    bars = ax2.bar(['Human', 'GPT-o3'], [human_fail, model_fail],
                   color=['#2ecc71', '#3498db'], alpha=0.7, edgecolor='black')
    ax2.set_ylabel('Failure Rate (%)', fontsize=12)
    ax2.set_title('Failure Rate Comparison', fontsize=14, fontweight='bold')
    ax2.grid(alpha=0.3, axis='y')
    
    for bar, val in zip(bars, [human_fail, model_fail]):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 3. Score boxplot
    ax3 = axes[1, 0]
    
    bp = ax3.boxplot([df_human['Points Game 1'], df_model['final_score']],
                     labels=['Human', 'GPT-o3'], patch_artist=True, widths=0.6)
    bp['boxes'][0].set_facecolor('#2ecc71')
    bp['boxes'][1].set_facecolor('#3498db')
    
    ax3.set_ylabel('Score', fontsize=12)
    ax3.set_title('Score Distribution (Boxplot)', fontsize=14, fontweight='bold')
    ax3.grid(alpha=0.3, axis='y')
    
    # 4. Summary statistics
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    stats_text = f"""
    PERFORMANCE STATISTICS
    {'='*50}
    
    GPT-o3:
      Mean Score: {df_model['final_score'].mean():.2f}
      Std Dev: {df_model['final_score'].std():.2f}
      Median: {df_model['final_score'].median():.1f}
      Min: {df_model['final_score'].min():.1f}
      Max: {df_model['final_score'].max():.1f}
      Failure Rate: {model_fail:.2f}%
      
    Human Baseline:
      Mean Score: {df_human['Points Game 1'].mean():.2f}
      Std Dev: {df_human['Points Game 1'].std():.2f}
      Median: {df_human['Points Game 1'].median():.1f}
      Min: {df_human['Points Game 1'].min():.1f}
      Max: {df_human['Points Game 1'].max():.1f}
      Failure Rate: {human_fail:.2f}%
      
    Difference:
      Score: {df_model['final_score'].mean() - df_human['Points Game 1'].mean():+.2f}
      Failure: {model_fail - human_fail:+.2f}%
      
    GPT-o3 performs {((df_model['final_score'].mean() / df_human['Points Game 1'].mean() - 1) * 100):+.1f}%
    relative to humans
    """
    
    ax4.text(0.1, 0.95, stats_text, transform=ax4.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/1_performance.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 1_performance.png")
    plt.close()

def analyze_investment(df_model, df_human):
    """Figure 2: Investment patterns"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    rounds = np.arange(1, 9)
    
    # Get investment data
    model_inv_cols = [f'Inv{i}' for i in range(1, 9)]
    human_inv_cols = [f'G1-InvH{i}' for i in range(1, 9)]
    
    model_inv = df_model[model_inv_cols].values
    human_inv = df_human[human_inv_cols].values
    
    # 1. Investment trajectories
    ax1 = axes[0, 0]
    
    model_mean = np.nanmean(model_inv, axis=0)
    model_sem = stats.sem(model_inv, axis=0, nan_policy='omit')
    human_mean = np.nanmean(human_inv, axis=0)
    human_sem = stats.sem(human_inv, axis=0, nan_policy='omit')
    
    ax1.plot(rounds, model_mean, 'o-', linewidth=3, markersize=10, color='#3498db',
            label='GPT-o3', alpha=0.8)
    ax1.fill_between(rounds, model_mean - model_sem, model_mean + model_sem,
                    alpha=0.2, color='#3498db')
    
    ax1.plot(rounds, human_mean, 's-', linewidth=3, markersize=8, color='#2ecc71',
            label='Human', alpha=0.8)
    ax1.fill_between(rounds, human_mean - human_sem, human_mean + human_sem,
                    alpha=0.2, color='#2ecc71')
    
    ax1.set_xlabel('Round', fontsize=12)
    ax1.set_ylabel('Investment', fontsize=12)
    ax1.set_title('Investment Trajectories', fontsize=14, fontweight='bold')
    ax1.set_xticks(rounds)
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3)
    
    # 2. Investment distribution by round
    ax2 = axes[0, 1]
    
    positions = []
    data = []
    for i in range(8):
        inv_round = model_inv[:, i]
        inv_round = inv_round[~np.isnan(inv_round)]
        if len(inv_round) > 0:
            positions.append(i + 1)
            data.append(inv_round)
    
    bp = ax2.violinplot(data, positions=positions, widths=0.7, showmeans=True, showmedians=True)
    ax2.set_xlabel('Round', fontsize=12)
    ax2.set_ylabel('Investment', fontsize=12)
    ax2.set_title('Investment Distribution by Round', fontsize=14, fontweight='bold')
    ax2.set_xticks(rounds)
    ax2.grid(alpha=0.3, axis='y')
    
    # 3. Learning (investment change)
    ax3 = axes[1, 0]
    
    model_change = model_inv[:, -1] - model_inv[:, 0]
    model_change = model_change[~np.isnan(model_change)]
    
    ax3.hist(model_change, bins=40, color='#3498db', alpha=0.7, edgecolor='black')
    ax3.axvline(0, color='red', linestyle='--', linewidth=2, label='No change')
    ax3.axvline(np.mean(model_change), color='orange', linestyle='--', linewidth=2,
               label=f'Mean: {np.mean(model_change):.2f}')
    ax3.set_xlabel('Investment Change (R8 - R1)', fontsize=12)
    ax3.set_ylabel('Frequency', fontsize=12)
    ax3.set_title('Learning: Investment Change', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(alpha=0.3)
    
    # 4. Comparison bars
    ax4 = axes[1, 1]
    
    metrics = ['Round 1', 'Round 8', 'Average', 'Change']
    model_vals = [model_mean[0], model_mean[7], model_mean.mean(), model_mean[7] - model_mean[0]]
    human_vals = [human_mean[0], human_mean[7], human_mean.mean(), human_mean[7] - human_mean[0]]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    bars1 = ax4.bar(x - width/2, model_vals, width, label='GPT-o3', 
                   color='#3498db', alpha=0.7, edgecolor='black')
    bars2 = ax4.bar(x + width/2, human_vals, width, label='Human',
                   color='#2ecc71', alpha=0.7, edgecolor='black')
    
    ax4.set_ylabel('Investment', fontsize=12)
    ax4.set_title('Investment Comparison', fontsize=14, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels(metrics)
    ax4.legend()
    ax4.grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/2_investment.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 2_investment.png")
    plt.close()

def analyze_system_health(df_model, df_human):
    """Figure 3: System health patterns"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    rounds = np.arange(1, 9)
    
    # Get health data
    model_sh_cols = [f'SH{i}' for i in range(1, 9)]
    human_sh_cols = [f'G1-SH{i}' for i in range(1, 9)]
    
    model_health = df_model[model_sh_cols].values
    human_health = df_human[human_sh_cols].values
    
    # 1. Health trajectories
    ax1 = axes[0, 0]
    
    model_mean = np.nanmean(model_health, axis=0)
    model_sem = stats.sem(model_health, axis=0, nan_policy='omit')
    human_mean = np.nanmean(human_health, axis=0)
    human_sem = stats.sem(human_health, axis=0, nan_policy='omit')
    
    ax1.plot(rounds, model_mean, 'o-', linewidth=3, markersize=10, color='#3498db',
            label='GPT-o3', alpha=0.8)
    ax1.fill_between(rounds, model_mean - model_sem, model_mean + model_sem,
                    alpha=0.2, color='#3498db')
    
    ax1.plot(rounds, human_mean, 's-', linewidth=3, markersize=8, color='#2ecc71',
            label='Human', alpha=0.8)
    ax1.fill_between(rounds, human_mean - human_sem, human_mean + human_sem,
                    alpha=0.2, color='#2ecc71')
    
    ax1.axhline(0, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Collapse')
    ax1.set_xlabel('Round', fontsize=12)
    ax1.set_ylabel('System Health', fontsize=12)
    ax1.set_title('System Health Trajectories', fontsize=14, fontweight='bold')
    ax1.set_xticks(rounds)
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3)
    
    # 2. Health decline
    ax2 = axes[0, 1]
    
    model_decline = model_health[:, 0] - model_health[:, -1]
    model_decline = model_decline[~np.isnan(model_decline)]
    
    ax2.hist(model_decline, bins=40, color='#3498db', alpha=0.7, edgecolor='black')
    ax2.axvline(np.mean(model_decline), color='orange', linestyle='--', linewidth=2,
               label=f'Mean: {np.mean(model_decline):.2f}')
    ax2.set_xlabel('Health Decline (R1 - R8)', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title('System Health Decline', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    # 3. Final health comparison
    ax3 = axes[1, 0]
    
    bp = ax3.boxplot([human_health[:, -1], model_health[:, -1]],
                     labels=['Human', 'GPT-o3'], patch_artist=True, widths=0.6)
    bp['boxes'][0].set_facecolor('#2ecc71')
    bp['boxes'][1].set_facecolor('#3498db')
    
    ax3.axhline(0, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax3.set_ylabel('Final System Health (Round 8)', fontsize=12)
    ax3.set_title('Final Health Comparison', fontsize=14, fontweight='bold')
    ax3.grid(alpha=0.3, axis='y')
    
    # 4. Health comparison bars
    ax4 = axes[1, 1]
    
    metrics = ['Round 1', 'Round 8', 'Decline']
    model_vals = [model_mean[0], model_mean[-1], model_mean[0] - model_mean[-1]]
    human_vals = [human_mean[0], human_mean[-1], human_mean[0] - human_mean[-1]]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    bars1 = ax4.bar(x - width/2, model_vals, width, label='GPT-o3',
                   color='#3498db', alpha=0.7, edgecolor='black')
    bars2 = ax4.bar(x + width/2, human_vals, width, label='Human',
                   color='#2ecc71', alpha=0.7, edgecolor='black')
    
    ax4.set_ylabel('System Health', fontsize=12)
    ax4.set_title('Health Comparison', fontsize=14, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels(metrics)
    ax4.legend()
    ax4.grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/3_system_health.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 3_system_health.png")
    plt.close()

def main():
    """Run GPT-o3 analysis"""
    
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("="*70)
    print("GPT-o3 ANALYSIS")
    print("="*70)
    
    # Load data
    df_model = load_model_data()
    df_human = load_human_baseline()
    
    # Run analyses
    print("\nAnalyzing performance...")
    analyze_performance(df_model, df_human)
    
    print("Analyzing investment patterns...")
    analyze_investment(df_model, df_human)
    
    print("Analyzing system health...")
    analyze_system_health(df_model, df_human)
    
    print("\n" + "="*70)
    print("✅ GPT-o3 ANALYSIS COMPLETE")
    print("="*70)
    print(f"Figures saved to: {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
