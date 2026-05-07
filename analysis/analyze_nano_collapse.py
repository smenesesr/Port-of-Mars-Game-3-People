#!/usr/bin/env python3
"""
GPT-4.1 Nano Collapse Analysis
Focus on failure patterns, collapse rounds, and system health trajectories
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import glob

# Paths
NANO_DIR = "../data/llm/gpt41nano"
HUMAN_DATA = "../data/human/game1_data_only.csv"
OUTPUT_DIR = "../figures"

def load_nano_data():
    """Load all GPT-4.1 nano data"""
    all_files = glob.glob(f"{NANO_DIR}/games_results_*.csv")
    
    dfs = []
    for file in all_files:
        df = pd.read_csv(file)
        # Extract config from filename
        parts = file.split('_')
        temp = parts[-2].replace('temp', '')
        dem = parts[-1].replace('dem', '').replace('.csv', '')
        df['temperature'] = float(temp)
        df['demographic'] = int(dem)
        df['config'] = f"temp{temp}_dem{dem}"
        dfs.append(df)
    
    combined = pd.concat(dfs, ignore_index=True)
    
    print(f"📊 Loaded {len(combined)} simulation runs")
    print(f"Configurations: {combined['config'].nunique()}")
    
    return combined

def load_human_baseline():
    """Load human data for comparison"""
    df = pd.read_csv(HUMAN_DATA)
    
    invh_cols = [f'G1-InvH{i}' for i in range(1, 9)]
    sh_cols = [f'G1-SH{i}' for i in range(1, 9)]
    
    required_cols = ['Points Game 1', 'fail-1'] + invh_cols + sh_cols
    df_clean = df.dropna(subset=required_cols).copy()
    
    print(f"📊 Loaded {len(df_clean)} human participants")
    print(f"Human failure rate: {(df_clean['fail-1'] == 1).mean() * 100:.1f}%")
    
    return df_clean

def find_collapse_round(row):
    """Find which round the system collapsed (SH reached 0 or would reach 0)"""
    for i in range(1, 9):
        sh = row[f'SH{i}']
        if pd.notna(sh):
            if sh <= 0:
                return i  # Collapsed in this round
        else:
            # No data for this round - check if previous round would cause collapse
            if i > 1:
                prev_sh = row[f'SH{i-1}']
                if pd.notna(prev_sh) and prev_sh <= 5:
                    # Would collapse at start of this round (base cost = 5)
                    return i
            return i  # Stopped here
    return 9  # Survived all rounds

def analyze_collapse_patterns(df_nano):
    """Figure 1: Collapse analysis"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Find collapse round for each run
    df_nano['collapse_round'] = df_nano.apply(find_collapse_round, axis=1)
    df_nano['collapsed'] = df_nano['collapse_round'] < 9
    
    # 1. Collapse round distribution
    ax1 = axes[0, 0]
    collapse_counts = df_nano[df_nano['collapsed']]['collapse_round'].value_counts().sort_index()
    
    ax1.bar(collapse_counts.index, collapse_counts.values, color='#e74c3c', alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Collapse Round', fontsize=12)
    ax1.set_ylabel('Number of Runs', fontsize=12)
    ax1.set_title('When Does the System Collapse?', fontsize=14, fontweight='bold')
    ax1.set_xticks(range(1, 9))
    ax1.grid(alpha=0.3, axis='y')
    
    # Add percentage labels
    total_collapsed = df_nano['collapsed'].sum()
    for round_num, count in collapse_counts.items():
        pct = count / total_collapsed * 100
        ax1.text(round_num, count, f'{pct:.1f}%', ha='center', va='bottom', fontsize=9)
    
    # 2. Survival curve
    ax2 = axes[0, 1]
    survival = []
    for round_num in range(1, 10):
        survived = (df_nano['collapse_round'] >= round_num).sum()
        survival.append(survived / len(df_nano) * 100)
    
    ax2.plot(range(1, 10), survival, 'o-', linewidth=3, markersize=10, color='#e74c3c', label='GPT-4.1 Nano')
    ax2.axhline(100, color='green', linestyle='--', linewidth=2, alpha=0.5, label='100% Survival')
    ax2.set_xlabel('Round', fontsize=12)
    ax2.set_ylabel('Survival Rate (%)', fontsize=12)
    ax2.set_title('System Survival Over Time', fontsize=14, fontweight='bold')
    ax2.set_xticks(range(1, 10))
    ax2.set_ylim(0, 105)
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    # 3. Failure rate by configuration
    ax3 = axes[0, 2]
    config_failure = df_nano.groupby('config')['collapsed'].mean() * 100
    config_failure = config_failure.sort_values()
    
    bars = ax3.barh(range(len(config_failure)), config_failure.values, color='#e74c3c', alpha=0.7, edgecolor='black')
    ax3.set_yticks(range(len(config_failure)))
    ax3.set_yticklabels(config_failure.index, fontsize=9)
    ax3.set_xlabel('Failure Rate (%)', fontsize=12)
    ax3.set_title('Failure Rate by Configuration', fontsize=14, fontweight='bold')
    ax3.set_xlim(0, 105)
    ax3.grid(alpha=0.3, axis='x')
    
    for i, (bar, val) in enumerate(zip(bars, config_failure.values)):
        ax3.text(val + 1, i, f'{val:.1f}%', va='center', fontsize=9)
    
    # 4. Average collapse round by config
    ax4 = axes[1, 0]
    config_collapse = df_nano[df_nano['collapsed']].groupby('config')['collapse_round'].mean().sort_values()
    
    bars = ax4.barh(range(len(config_collapse)), config_collapse.values, color='#3498db', alpha=0.7, edgecolor='black')
    ax4.set_yticks(range(len(config_collapse)))
    ax4.set_yticklabels(config_collapse.index, fontsize=9)
    ax4.set_xlabel('Average Collapse Round', fontsize=12)
    ax4.set_title('When Do They Collapse? (by config)', fontsize=14, fontweight='bold')
    ax4.grid(alpha=0.3, axis='x')
    
    for i, (bar, val) in enumerate(zip(bars, config_collapse.values)):
        ax4.text(val + 0.1, i, f'{val:.2f}', va='center', fontsize=9)
    
    # 5. Collapse round histogram
    ax5 = axes[1, 1]
    ax5.hist(df_nano[df_nano['collapsed']]['collapse_round'], bins=np.arange(0.5, 9.5, 1),
            color='#e74c3c', alpha=0.7, edgecolor='black')
    ax5.axvline(df_nano[df_nano['collapsed']]['collapse_round'].mean(), color='orange', 
               linestyle='--', linewidth=2, label=f'Mean: {df_nano[df_nano["collapsed"]]["collapse_round"].mean():.2f}')
    ax5.set_xlabel('Collapse Round', fontsize=12)
    ax5.set_ylabel('Frequency', fontsize=12)
    ax5.set_title('Distribution of Collapse Rounds', fontsize=14, fontweight='bold')
    ax5.legend()
    ax5.grid(alpha=0.3)
    
    # 6. Summary statistics
    ax6 = axes[1, 2]
    ax6.axis('off')
    
    stats_text = f"""
    COLLAPSE STATISTICS
    {'='*40}
    
    Total Runs: {len(df_nano):,}
    
    Collapsed: {df_nano['collapsed'].sum():,} ({df_nano['collapsed'].mean()*100:.1f}%)
    Survived: {(~df_nano['collapsed']).sum():,} ({(~df_nano['collapsed']).mean()*100:.1f}%)
    
    Collapse Rounds:
      Mean: {df_nano[df_nano['collapsed']]['collapse_round'].mean():.2f}
      Median: {df_nano[df_nano['collapsed']]['collapse_round'].median():.1f}
      Mode: {df_nano[df_nano['collapsed']]['collapse_round'].mode()[0] if len(df_nano[df_nano['collapsed']]) > 0 else 'N/A'}
      
    Earliest Collapse: Round {df_nano[df_nano['collapsed']]['collapse_round'].min():.0f}
    Latest Collapse: Round {df_nano[df_nano['collapsed']]['collapse_round'].max():.0f}
    
    By Round:
    """
    
    for round_num in range(1, 9):
        count = (df_nano['collapse_round'] == round_num).sum()
        pct = count / len(df_nano) * 100
        stats_text += f"  Round {round_num}: {count:4d} ({pct:5.1f}%)\n"
    
    ax6.text(0.1, 0.95, stats_text, transform=ax6.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/1_collapse_analysis.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 1_collapse_analysis.png")
    plt.close()
    
    return df_nano

def analyze_investment_trajectories(df_nano, df_human):
    """Figure 2: Investment patterns leading to collapse"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    rounds = np.arange(1, 9)
    
    # Get investment columns
    inv_cols = [f'Inv{i}' for i in range(1, 9)]
    
    # 1. Average investment trajectory (nano vs human)
    ax1 = axes[0, 0]
    
    # Nano
    nano_inv = df_nano[inv_cols].values
    nano_mean = np.nanmean(nano_inv, axis=0)
    nano_sem = stats.sem(nano_inv, axis=0, nan_policy='omit')
    
    ax1.plot(rounds, nano_mean, 'o-', linewidth=3, markersize=10, color='#e74c3c', 
            label='GPT-4.1 Nano', alpha=0.8)
    ax1.fill_between(rounds, nano_mean - nano_sem, nano_mean + nano_sem, alpha=0.2, color='#e74c3c')
    
    # Human
    human_inv_cols = [f'G1-InvH{i}' for i in range(1, 9)]
    human_inv = df_human[human_inv_cols].values
    human_mean = np.nanmean(human_inv, axis=0)
    human_sem = stats.sem(human_inv, axis=0, nan_policy='omit')
    
    ax1.plot(rounds, human_mean, 's-', linewidth=3, markersize=8, color='#2ecc71',
            label='Human Baseline', alpha=0.8)
    ax1.fill_between(rounds, human_mean - human_sem, human_mean + human_sem, alpha=0.2, color='#2ecc71')
    
    ax1.set_xlabel('Round', fontsize=12)
    ax1.set_ylabel('Investment', fontsize=12)
    ax1.set_title('Investment: Nano vs Human', fontsize=14, fontweight='bold')
    ax1.set_xticks(rounds)
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3)
    
    # 2. Investment by collapse round
    ax2 = axes[0, 1]
    
    for collapse_round in [1, 2, 3, 4, 5]:
        group = df_nano[df_nano['collapse_round'] == collapse_round]
        if len(group) > 10:
            group_inv = group[inv_cols].values
            mean_inv = np.nanmean(group_inv, axis=0)
            ax2.plot(rounds, mean_inv, 'o-', linewidth=2, markersize=6,
                    label=f'Collapse R{collapse_round} (n={len(group)})', alpha=0.7)
    
    ax2.set_xlabel('Round', fontsize=12)
    ax2.set_ylabel('Investment', fontsize=12)
    ax2.set_title('Investment by Collapse Round', fontsize=14, fontweight='bold')
    ax2.set_xticks(rounds)
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    
    # 3. Investment distribution by round
    ax3 = axes[0, 2]
    
    positions = []
    data = []
    for i, round_num in enumerate(rounds):
        inv_round = nano_inv[:, i]
        inv_round = inv_round[~np.isnan(inv_round)]
        if len(inv_round) > 0:
            positions.append(round_num)
            data.append(inv_round)
    
    bp = ax3.violinplot(data, positions=positions, widths=0.7, showmeans=True, showmedians=True)
    ax3.set_xlabel('Round', fontsize=12)
    ax3.set_ylabel('Investment', fontsize=12)
    ax3.set_title('Investment Distribution by Round', fontsize=14, fontweight='bold')
    ax3.set_xticks(rounds)
    ax3.grid(alpha=0.3, axis='y')
    
    # 4. First vs last investment
    ax4 = axes[1, 0]
    
    first_inv = []
    last_valid_inv = []
    for _, row in df_nano.iterrows():
        if pd.notna(row['Inv1']):
            collapse_r = row['collapse_round']
            if collapse_r < 9:
                last_inv = row[f'Inv{collapse_r}']
            else:
                last_inv = row['Inv8']
            if pd.notna(last_inv):
                first_inv.append(row['Inv1'])
                last_valid_inv.append(last_inv)
    
    if len(first_inv) > 0:
        ax4.scatter(first_inv, last_valid_inv, alpha=0.3, s=20, color='#e74c3c')
        ax4.plot([0, 10], [0, 10], 'k--', linewidth=2, alpha=0.5, label='No change')
    ax4.set_xlabel('Round 1 Investment', fontsize=12)
    ax4.set_ylabel('Final Round Investment', fontsize=12)
    ax4.set_title('First vs Final Investment', fontsize=14, fontweight='bold')
    ax4.legend()
    ax4.grid(alpha=0.3)
    ax4.set_xlim(0, 10)
    ax4.set_ylim(0, 10)
    
    # 5. Investment change over time
    ax5 = axes[1, 1]
    
    inv_changes = []
    for _, row in df_nano.iterrows():
        inv_vals = [row[f'Inv{i}'] for i in range(1, 9) if pd.notna(row[f'Inv{i}'])]
        if len(inv_vals) >= 2:
            change = inv_vals[-1] - inv_vals[0]
            inv_changes.append(change)
    
    ax5.hist(inv_changes, bins=40, color='#3498db', alpha=0.7, edgecolor='black')
    ax5.axvline(0, color='red', linestyle='--', linewidth=2, label='No change')
    ax5.axvline(np.mean(inv_changes), color='orange', linestyle='--', linewidth=2,
               label=f'Mean: {np.mean(inv_changes):.2f}')
    ax5.set_xlabel('Investment Change (Last - First)', fontsize=12)
    ax5.set_ylabel('Frequency', fontsize=12)
    ax5.set_title('Investment Change Distribution', fontsize=14, fontweight='bold')
    ax5.legend()
    ax5.grid(alpha=0.3)
    
    # 6. Comparison: Nano vs Human investment stats
    ax6 = axes[1, 2]
    
    metrics = ['Round 1', 'Round 8', 'Average', 'Change']
    nano_vals = [
        nano_mean[0],
        nano_mean[7],
        nano_mean.mean(),
        nano_mean[7] - nano_mean[0]
    ]
    human_vals = [
        human_mean[0],
        human_mean[7],
        human_mean.mean(),
        human_mean[7] - human_mean[0]
    ]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    bars1 = ax6.bar(x - width/2, nano_vals, width, label='Nano', color='#e74c3c', alpha=0.7, edgecolor='black')
    bars2 = ax6.bar(x + width/2, human_vals, width, label='Human', color='#2ecc71', alpha=0.7, edgecolor='black')
    
    ax6.set_ylabel('Investment', fontsize=12)
    ax6.set_title('Nano vs Human Investment Comparison', fontsize=14, fontweight='bold')
    ax6.set_xticks(x)
    ax6.set_xticklabels(metrics)
    ax6.legend()
    ax6.grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/2_investment_trajectories.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 2_investment_trajectories.png")
    plt.close()


def analyze_system_health(df_nano, df_human):
    """Figure 3: System health trajectories and collapse dynamics"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    rounds = np.arange(1, 9)
    
    # Get health columns
    sh_cols = [f'SH{i}' for i in range(1, 9)]
    
    # 1. Average health trajectory (nano vs human)
    ax1 = axes[0, 0]
    
    # Nano
    nano_health = df_nano[sh_cols].values
    nano_mean = np.nanmean(nano_health, axis=0)
    nano_sem = stats.sem(nano_health, axis=0, nan_policy='omit')
    
    ax1.plot(rounds, nano_mean, 'o-', linewidth=3, markersize=10, color='#e74c3c',
            label='GPT-4.1 Nano', alpha=0.8)
    ax1.fill_between(rounds, nano_mean - nano_sem, nano_mean + nano_sem, alpha=0.2, color='#e74c3c')
    
    # Human
    human_sh_cols = [f'G1-SH{i}' for i in range(1, 9)]
    human_health = df_human[human_sh_cols].values
    human_mean = np.nanmean(human_health, axis=0)
    human_sem = stats.sem(human_health, axis=0, nan_policy='omit')
    
    ax1.plot(rounds, human_mean, 's-', linewidth=3, markersize=8, color='#2ecc71',
            label='Human Baseline', alpha=0.8)
    ax1.fill_between(rounds, human_mean - human_sem, human_mean + human_sem, alpha=0.2, color='#2ecc71')
    
    ax1.axhline(0, color='black', linestyle='--', linewidth=2, alpha=0.5, label='Collapse threshold')
    ax1.set_xlabel('Round', fontsize=12)
    ax1.set_ylabel('System Health', fontsize=12)
    ax1.set_title('System Health: Nano vs Human', fontsize=14, fontweight='bold')
    ax1.set_xticks(rounds)
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3)
    
    # 2. Health by collapse round
    ax2 = axes[0, 1]
    
    for collapse_round in [1, 2, 3, 4, 5]:
        group = df_nano[df_nano['collapse_round'] == collapse_round]
        if len(group) > 10:
            group_health = group[sh_cols].values
            mean_health = np.nanmean(group_health, axis=0)
            ax2.plot(rounds, mean_health, 'o-', linewidth=2, markersize=6,
                    label=f'Collapse R{collapse_round} (n={len(group)})', alpha=0.7)
    
    ax2.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax2.set_xlabel('Round', fontsize=12)
    ax2.set_ylabel('System Health', fontsize=12)
    ax2.set_title('Health by Collapse Round', fontsize=14, fontweight='bold')
    ax2.set_xticks(rounds)
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    
    # 3. Health decline rate
    ax3 = axes[0, 2]
    
    health_declines = []
    for _, row in df_nano.iterrows():
        sh1 = row['SH1']
        collapse_r = row['collapse_round']
        if collapse_r < 9:
            sh_last = row[f'SH{collapse_r}']
        else:
            sh_last = row['SH8']
        
        if pd.notna(sh1) and pd.notna(sh_last):
            decline = sh1 - sh_last
            health_declines.append(decline)
    
    ax3.hist(health_declines, bins=40, color='#e74c3c', alpha=0.7, edgecolor='black')
    ax3.axvline(np.mean(health_declines), color='orange', linestyle='--', linewidth=2,
               label=f'Mean: {np.mean(health_declines):.2f}')
    ax3.set_xlabel('Health Decline (Start - End)', fontsize=12)
    ax3.set_ylabel('Frequency', fontsize=12)
    ax3.set_title('System Health Decline Distribution', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(alpha=0.3)
    
    # 4. Health vs Investment correlation
    ax4 = axes[1, 0]
    
    # Calculate average investment and final health for each run
    avg_investments = []
    final_healths = []
    for _, row in df_nano.iterrows():
        inv_vals = [row[f'Inv{i}'] for i in range(1, 9) if pd.notna(row[f'Inv{i}'])]
        if len(inv_vals) > 0:
            avg_inv = np.mean(inv_vals)
            collapse_r = row['collapse_round']
            if collapse_r < 9:
                final_health = row[f'SH{collapse_r}']
            else:
                final_health = row['SH8']
            
            if pd.notna(final_health):
                avg_investments.append(avg_inv)
                final_healths.append(final_health)
    
    ax4.scatter(avg_investments, final_healths, alpha=0.3, s=20, color='#3498db')
    
    if len(avg_investments) > 0:
        corr = np.corrcoef(avg_investments, final_healths)[0, 1]
        slope, intercept = np.polyfit(avg_investments, final_healths, 1)
        x_line = np.linspace(min(avg_investments), max(avg_investments), 100)
        ax4.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2,
                label=f'r={corr:.3f}')
    
    ax4.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax4.set_xlabel('Average Investment', fontsize=12)
    ax4.set_ylabel('Final System Health', fontsize=12)
    ax4.set_title('Investment vs Final Health', fontsize=14, fontweight='bold')
    ax4.legend()
    ax4.grid(alpha=0.3)
    
    # 5. Health distribution by round
    ax5 = axes[1, 1]
    
    positions = []
    data = []
    for i, round_num in enumerate(rounds):
        health_round = nano_health[:, i]
        health_round = health_round[~np.isnan(health_round)]
        if len(health_round) > 0:
            positions.append(round_num)
            data.append(health_round)
    
    bp = ax5.violinplot(data, positions=positions, widths=0.7, showmeans=True, showmedians=True)
    ax5.axhline(0, color='red', linestyle='--', linewidth=2, alpha=0.5, label='Collapse')
    ax5.set_xlabel('Round', fontsize=12)
    ax5.set_ylabel('System Health', fontsize=12)
    ax5.set_title('Health Distribution by Round', fontsize=14, fontweight='bold')
    ax5.set_xticks(rounds)
    ax5.legend()
    ax5.grid(alpha=0.3, axis='y')
    
    # 6. Comparison: Nano vs Human health stats
    ax6 = axes[1, 2]
    
    metrics = ['Round 1', 'Round 8', 'Decline', 'Final<0']
    nano_vals = [
        nano_mean[0],
        nano_mean[7],
        nano_mean[0] - nano_mean[7],
        (nano_health[:, 7] <= 0).sum() / len(nano_health) * 100
    ]
    human_vals = [
        human_mean[0],
        human_mean[7],
        human_mean[0] - human_mean[7],
        (human_health[:, 7] <= 0).sum() / len(human_health) * 100
    ]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    bars1 = ax6.bar(x - width/2, nano_vals, width, label='Nano', color='#e74c3c', alpha=0.7, edgecolor='black')
    bars2 = ax6.bar(x + width/2, human_vals, width, label='Human', color='#2ecc71', alpha=0.7, edgecolor='black')
    
    ax6.set_ylabel('Value', fontsize=12)
    ax6.set_title('Nano vs Human Health Comparison', fontsize=14, fontweight='bold')
    ax6.set_xticks(x)
    ax6.set_xticklabels(metrics, fontsize=10)
    ax6.legend()
    ax6.grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/3_system_health.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 3_system_health.png")
    plt.close()


def main():
    """Run GPT-4.1 Nano collapse analysis"""
    
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("="*70)
    print("GPT-4.1 NANO COLLAPSE ANALYSIS")
    print("="*70)
    
    # Load data
    df_nano = load_nano_data()
    df_human = load_human_baseline()
    
    # Run analyses
    print("\n" + "="*70)
    print("ANALYZING COLLAPSE PATTERNS...")
    print("="*70)
    df_nano = analyze_collapse_patterns(df_nano)
    
    print("\n" + "="*70)
    print("ANALYZING INVESTMENT TRAJECTORIES...")
    print("="*70)
    analyze_investment_trajectories(df_nano, df_human)
    
    print("\n" + "="*70)
    print("ANALYZING SYSTEM HEALTH...")
    print("="*70)
    analyze_system_health(df_nano, df_human)
    
    print("\n" + "="*70)
    print("✅ ANALYSIS COMPLETE")
    print("="*70)
    print(f"Figures saved to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
