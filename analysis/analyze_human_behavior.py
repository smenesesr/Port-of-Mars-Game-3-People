#!/usr/bin/env python3
"""
Comprehensive analysis of human behavior in the investment game
Creates separate figures for each aspect of behavior
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Paths
HUMAN_DATA = "../data/human/game1_data_only.csv"
OUTPUT_DIR = "../figures"

def load_data():
    """Load and prepare human data"""
    df = pd.read_csv(HUMAN_DATA)
    
    # Clean numeric columns
    df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
    df['risk taking'] = pd.to_numeric(df['risk taking'], errors='coerce')
    df['degrees'] = pd.to_numeric(df['degrees'], errors='coerce')
    df['Points Game 1'] = pd.to_numeric(df['Points Game 1'], errors='coerce')
    df['fail-1'] = pd.to_numeric(df['fail-1'], errors='coerce')
    
    # Game columns
    invh_cols = [f'G1-InvH{i}' for i in range(1, 9)]
    invp_cols = [f'G1-InvP{i}' for i in range(1, 9)]
    nd_cols = [f'G1-ND{i}' for i in range(1, 9)]
    sh_cols = [f'G1-SH{i}' for i in range(1, 9)]
    
    # Keep complete data
    required_cols = ['Age', 'Sex', 'risk taking', 'degrees', 'Points Game 1', 'fail-1'] + invh_cols + invp_cols + nd_cols + sh_cols
    df_clean = df.dropna(subset=required_cols).copy()
    
    print(f"📊 Loaded {len(df_clean)} participants with complete data")
    
    return df_clean, invh_cols, invp_cols, nd_cols, sh_cols


def analyze_performance(df):
    """Figure 1: Performance metrics - failure rate and score distribution"""
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 1. Failure rate
    ax1 = axes[0]
    failure_rate = (df['fail-1'] == 1).mean() * 100
    success_rate = 100 - failure_rate
    
    bars = ax1.bar(['Success', 'Failure'], [success_rate, failure_rate], 
                   color=['#2ecc71', '#e74c3c'], alpha=0.7, edgecolor='black')
    ax1.set_ylabel('Percentage (%)', fontsize=12)
    ax1.set_title('System Outcome', fontsize=14, fontweight='bold')
    ax1.set_ylim(0, 100)
    
    # Add percentage labels
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 2. Score distribution
    ax2 = axes[1]
    scores = df['Points Game 1']
    ax2.hist(scores, bins=30, color='#3498db', alpha=0.7, edgecolor='black')
    ax2.axvline(scores.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {scores.mean():.1f}')
    ax2.axvline(scores.median(), color='orange', linestyle='--', linewidth=2, label=f'Median: {scores.median():.1f}')
    ax2.set_xlabel('Points', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title('Score Distribution', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    # 3. Score by outcome
    ax3 = axes[2]
    success_scores = df[df['fail-1'] == 0]['Points Game 1']
    failure_scores = df[df['fail-1'] == 1]['Points Game 1']
    
    bp = ax3.boxplot([success_scores, failure_scores], 
                     labels=['Success', 'Failure'],
                     patch_artist=True,
                     widths=0.6)
    
    bp['boxes'][0].set_facecolor('#2ecc71')
    bp['boxes'][1].set_facecolor('#e74c3c')
    
    ax3.set_ylabel('Points', fontsize=12)
    ax3.set_title('Score by Outcome', fontsize=14, fontweight='bold')
    ax3.grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/1_performance.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 1_performance.png")
    plt.close()
    
    # Print statistics
    print(f"\n{'='*60}")
    print("PERFORMANCE STATISTICS")
    print(f"{'='*60}")
    print(f"Failure rate: {failure_rate:.1f}%")
    print(f"Mean score: {scores.mean():.2f} ± {scores.std():.2f}")
    print(f"Median score: {scores.median():.2f}")
    print(f"Score range: [{scores.min():.1f}, {scores.max():.1f}]")
    print(f"Success mean: {success_scores.mean():.2f}")
    print(f"Failure mean: {failure_scores.mean():.2f}")


def analyze_investment_by_round(df, invh_cols):
    """Figure 2: Investment behavior by round"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    rounds = np.arange(1, 9)
    investments = df[invh_cols].values
    
    # 1. Mean investment by round with confidence interval
    ax1 = axes[0, 0]
    mean_inv = investments.mean(axis=0)
    std_inv = investments.std(axis=0)
    sem_inv = stats.sem(investments, axis=0)
    ci_inv = 1.96 * sem_inv
    
    ax1.plot(rounds, mean_inv, 'o-', linewidth=2, markersize=8, color='#3498db', label='Mean')
    ax1.fill_between(rounds, mean_inv - ci_inv, mean_inv + ci_inv, alpha=0.3, color='#3498db', label='95% CI')
    ax1.set_xlabel('Round', fontsize=12)
    ax1.set_ylabel('Investment', fontsize=12)
    ax1.set_title('Average Investment by Round', fontsize=14, fontweight='bold')
    ax1.set_xticks(rounds)
    ax1.grid(alpha=0.3)
    ax1.legend()
    
    # 2. Distribution by round (violin plot)
    ax2 = axes[0, 1]
    inv_df = pd.DataFrame(investments, columns=[f'R{i}' for i in rounds])
    inv_long = inv_df.melt(var_name='Round', value_name='Investment')
    inv_long['Round'] = inv_long['Round'].str[1:].astype(int)
    
    parts = ax2.violinplot([investments[:, i] for i in range(8)], positions=rounds, 
                           widths=0.7, showmeans=True, showmedians=True)
    ax2.set_xlabel('Round', fontsize=12)
    ax2.set_ylabel('Investment', fontsize=12)
    ax2.set_title('Investment Distribution by Round', fontsize=14, fontweight='bold')
    ax2.set_xticks(rounds)
    ax2.grid(alpha=0.3, axis='y')
    
    # 3. Heatmap of individual trajectories (sample)
    ax3 = axes[1, 0]
    sample_size = min(100, len(investments))
    sample_idx = np.random.choice(len(investments), sample_size, replace=False)
    im = ax3.imshow(investments[sample_idx], aspect='auto', cmap='YlOrRd', interpolation='nearest')
    ax3.set_xlabel('Round', fontsize=12)
    ax3.set_ylabel('Participant (sample)', fontsize=12)
    ax3.set_title(f'Investment Trajectories (n={sample_size})', fontsize=14, fontweight='bold')
    ax3.set_xticks(np.arange(8))
    ax3.set_xticklabels(rounds)
    plt.colorbar(im, ax=ax3, label='Investment')
    
    # 4. Investment variance by round
    ax4 = axes[1, 1]
    variance = investments.var(axis=0)
    ax4.bar(rounds, variance, color='#e74c3c', alpha=0.7, edgecolor='black')
    ax4.set_xlabel('Round', fontsize=12)
    ax4.set_ylabel('Variance', fontsize=12)
    ax4.set_title('Investment Variance by Round', fontsize=14, fontweight='bold')
    ax4.set_xticks(rounds)
    ax4.grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/2_investment_by_round.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 2_investment_by_round.png")
    plt.close()
    
    print(f"\n{'='*60}")
    print("INVESTMENT BY ROUND")
    print(f"{'='*60}")
    for i, r in enumerate(rounds):
        print(f"Round {r}: {mean_inv[i]:.2f} ± {std_inv[i]:.2f}")


def analyze_learning_dynamics(df, invh_cols):
    """Figure 3: Learning dynamics - how investment changes over time"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    investments = df[invh_cols].values
    rounds = np.arange(1, 9)
    
    # Calculate learning metrics
    first_half = investments[:, :4].mean(axis=1)
    second_half = investments[:, 4:].mean(axis=1)
    learning = second_half - first_half
    
    # Calculate slopes
    slopes = []
    for inv in investments:
        slope, _ = np.polyfit(rounds, inv, 1)
        slopes.append(slope)
    slopes = np.array(slopes)
    
    # 1. Learning distribution (second half - first half)
    ax1 = axes[0, 0]
    ax1.hist(learning, bins=40, color='#9b59b6', alpha=0.7, edgecolor='black')
    ax1.axvline(0, color='red', linestyle='--', linewidth=2, label='No change')
    ax1.axvline(learning.mean(), color='orange', linestyle='--', linewidth=2, 
                label=f'Mean: {learning.mean():.2f}')
    ax1.set_xlabel('Change in Investment (2nd half - 1st half)', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.set_title('Learning: Investment Change', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # 2. Slope distribution
    ax2 = axes[0, 1]
    ax2.hist(slopes, bins=40, color='#1abc9c', alpha=0.7, edgecolor='black')
    ax2.axvline(0, color='red', linestyle='--', linewidth=2, label='No trend')
    ax2.axvline(slopes.mean(), color='orange', linestyle='--', linewidth=2,
                label=f'Mean: {slopes.mean():.3f}')
    ax2.set_xlabel('Investment Slope (per round)', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title('Learning Trend (Linear Slope)', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    # 3. Learning categories
    ax3 = axes[1, 0]
    increasers = (slopes > 0.1).sum()
    decreasers = (slopes < -0.1).sum()
    stable = ((slopes >= -0.1) & (slopes <= 0.1)).sum()
    
    categories = ['Increasers\n(slope > 0.1)', 'Stable\n(-0.1 to 0.1)', 'Decreasers\n(slope < -0.1)']
    counts = [increasers, stable, decreasers]
    colors = ['#2ecc71', '#f39c12', '#e74c3c']
    
    bars = ax3.bar(categories, counts, color=colors, alpha=0.7, edgecolor='black')
    ax3.set_ylabel('Number of Participants', fontsize=12)
    ax3.set_title('Learning Categories', fontsize=14, fontweight='bold')
    ax3.grid(alpha=0.3, axis='y')
    
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        pct = count / len(slopes) * 100
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{count}\n({pct:.1f}%)', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 4. First vs second half scatter
    ax4 = axes[1, 1]
    ax4.scatter(first_half, second_half, alpha=0.5, s=30, color='#3498db')
    ax4.plot([0, 10], [0, 10], 'r--', linewidth=2, label='No change')
    ax4.set_xlabel('First Half Average Investment', fontsize=12)
    ax4.set_ylabel('Second Half Average Investment', fontsize=12)
    ax4.set_title('Investment: First vs Second Half', fontsize=14, fontweight='bold')
    ax4.legend()
    ax4.grid(alpha=0.3)
    ax4.set_xlim(0, 10)
    ax4.set_ylim(0, 10)
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/3_learning_dynamics.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 3_learning_dynamics.png")
    plt.close()
    
    print(f"\n{'='*60}")
    print("LEARNING DYNAMICS")
    print(f"{'='*60}")
    print(f"Mean learning (2nd - 1st half): {learning.mean():.3f} ± {learning.std():.3f}")
    print(f"Mean slope: {slopes.mean():.3f} ± {slopes.std():.3f}")
    print(f"Increasers: {increasers} ({increasers/len(slopes)*100:.1f}%)")
    print(f"Stable: {stable} ({stable/len(slopes)*100:.1f}%)")
    print(f"Decreasers: {decreasers} ({decreasers/len(slopes)*100:.1f}%)")


def analyze_response_to_teammates(df, invh_cols, invp_cols, nd_cols):
    """Figure 4: Response to teammates' behavior"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    own_inv = df[invh_cols].values
    partner_inv = df[invp_cols].values
    neighbor_diff = df[nd_cols].values
    
    # 1. Own vs partner investment (all rounds combined)
    ax1 = axes[0, 0]
    ax1.scatter(partner_inv.flatten(), own_inv.flatten(), alpha=0.3, s=10, color='#3498db')
    ax1.plot([0, 10], [0, 10], 'r--', linewidth=2, label='Perfect matching')
    
    # Add regression line
    mask = ~np.isnan(partner_inv.flatten()) & ~np.isnan(own_inv.flatten())
    slope, intercept = np.polyfit(partner_inv.flatten()[mask], own_inv.flatten()[mask], 1)
    x_line = np.array([0, 10])
    ax1.plot(x_line, slope * x_line + intercept, 'g-', linewidth=2, 
            label=f'Fit: y={slope:.2f}x+{intercept:.2f}')
    
    ax1.set_xlabel("Partners' Investment", fontsize=12)
    ax1.set_ylabel('Own Investment', fontsize=12)
    ax1.set_title('Response to Partners (All Rounds)', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    
    # 2. Neighbor difference by round
    ax2 = axes[0, 1]
    rounds = np.arange(1, 9)
    mean_nd = neighbor_diff.mean(axis=0)
    sem_nd = stats.sem(neighbor_diff, axis=0)
    ci_nd = 1.96 * sem_nd
    
    ax2.plot(rounds, mean_nd, 'o-', linewidth=2, markersize=8, color='#e74c3c')
    ax2.fill_between(rounds, mean_nd - ci_nd, mean_nd + ci_nd, alpha=0.3, color='#e74c3c')
    ax2.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax2.set_xlabel('Round', fontsize=12)
    ax2.set_ylabel('Neighbor Difference (Own - Partners)', fontsize=12)
    ax2.set_title('Average Neighbor Difference by Round', fontsize=14, fontweight='bold')
    ax2.set_xticks(rounds)
    ax2.grid(alpha=0.3)
    
    # 3. Distribution of average neighbor difference
    ax3 = axes[1, 0]
    avg_nd = neighbor_diff.mean(axis=1)
    ax3.hist(avg_nd, bins=40, color='#9b59b6', alpha=0.7, edgecolor='black')
    ax3.axvline(0, color='red', linestyle='--', linewidth=2, label='Perfect matching')
    ax3.axvline(avg_nd.mean(), color='orange', linestyle='--', linewidth=2,
                label=f'Mean: {avg_nd.mean():.2f}')
    ax3.set_xlabel('Average Neighbor Difference', fontsize=12)
    ax3.set_ylabel('Frequency', fontsize=12)
    ax3.set_title('Distribution of Neighbor Difference', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(alpha=0.3)
    
    # 4. Response categories
    ax4 = axes[1, 1]
    over_contributors = (avg_nd > 0.5).sum()
    matchers = ((avg_nd >= -0.5) & (avg_nd <= 0.5)).sum()
    free_riders = (avg_nd < -0.5).sum()
    
    categories = ['Free-riders\n(ND < -0.5)', 'Matchers\n(-0.5 to 0.5)', 'Over-contributors\n(ND > 0.5)']
    counts = [free_riders, matchers, over_contributors]
    colors = ['#e74c3c', '#f39c12', '#2ecc71']
    
    bars = ax4.bar(categories, counts, color=colors, alpha=0.7, edgecolor='black')
    ax4.set_ylabel('Number of Participants', fontsize=12)
    ax4.set_title('Response Categories', fontsize=14, fontweight='bold')
    ax4.grid(alpha=0.3, axis='y')
    
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        pct = count / len(avg_nd) * 100
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{count}\n({pct:.1f}%)', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/4_response_to_teammates.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 4_response_to_teammates.png")
    plt.close()
    
    print(f"\n{'='*60}")
    print("RESPONSE TO TEAMMATES")
    print(f"{'='*60}")
    print(f"Correlation (own vs partner): {np.corrcoef(own_inv.flatten()[mask], partner_inv.flatten()[mask])[0,1]:.3f}")
    print(f"Response slope: {slope:.3f}")
    print(f"Mean neighbor difference: {avg_nd.mean():.3f} ± {avg_nd.std():.3f}")
    print(f"Free-riders: {free_riders} ({free_riders/len(avg_nd)*100:.1f}%)")
    print(f"Matchers: {matchers} ({matchers/len(avg_nd)*100:.1f}%)")
    print(f"Over-contributors: {over_contributors} ({over_contributors/len(avg_nd)*100:.1f}%)")


def analyze_response_to_health(df, invh_cols, sh_cols):
    """Figure 5: Response to system health"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    investments = df[invh_cols].values
    system_health = df[sh_cols].values
    rounds = np.arange(1, 9)
    
    # 1. System health trajectory
    ax1 = axes[0, 0]
    mean_sh = system_health.mean(axis=0)
    sem_sh = stats.sem(system_health, axis=0)
    ci_sh = 1.96 * sem_sh
    
    ax1.plot(rounds, mean_sh, 'o-', linewidth=2, markersize=8, color='#e74c3c')
    ax1.fill_between(rounds, mean_sh - ci_sh, mean_sh + ci_sh, alpha=0.3, color='#e74c3c')
    ax1.axhline(25, color='green', linestyle='--', linewidth=2, alpha=0.5, label='Starting health')
    ax1.set_xlabel('Round', fontsize=12)
    ax1.set_ylabel('System Health', fontsize=12)
    ax1.set_title('Average System Health by Round', fontsize=14, fontweight='bold')
    ax1.set_xticks(rounds)
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # 2. Investment vs system health (scatter)
    ax2 = axes[0, 1]
    ax2.scatter(system_health.flatten(), investments.flatten(), alpha=0.3, s=10, color='#3498db')
    
    # Add regression line
    mask = ~np.isnan(system_health.flatten()) & ~np.isnan(investments.flatten())
    slope, intercept = np.polyfit(system_health.flatten()[mask], investments.flatten()[mask], 1)
    x_line = np.linspace(0, 25, 100)
    ax2.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2,
            label=f'Fit: y={slope:.3f}x+{intercept:.2f}')
    
    ax2.set_xlabel('System Health', fontsize=12)
    ax2.set_ylabel('Investment', fontsize=12)
    ax2.set_title('Investment vs System Health', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    # 3. Investment change when health is low vs high
    ax3 = axes[1, 0]
    
    # Calculate investment when health is low (<10) vs high (>15)
    low_health_inv = []
    high_health_inv = []
    
    for i in range(len(investments)):
        for r in range(8):
            if system_health[i, r] < 10:
                low_health_inv.append(investments[i, r])
            elif system_health[i, r] > 15:
                high_health_inv.append(investments[i, r])
    
    bp = ax3.boxplot([high_health_inv, low_health_inv],
                     labels=['High Health\n(>15)', 'Low Health\n(<10)'],
                     patch_artist=True,
                     widths=0.6)
    
    bp['boxes'][0].set_facecolor('#2ecc71')
    bp['boxes'][1].set_facecolor('#e74c3c')
    
    ax3.set_ylabel('Investment', fontsize=12)
    ax3.set_title('Investment by System Health Level', fontsize=14, fontweight='bold')
    ax3.grid(alpha=0.3, axis='y')
    
    # 4. Health change by round
    ax4 = axes[1, 1]
    health_changes = np.diff(system_health, axis=1)
    mean_change = health_changes.mean(axis=0)
    sem_change = stats.sem(health_changes, axis=0)
    ci_change = 1.96 * sem_change
    
    change_rounds = np.arange(2, 9)
    ax4.plot(change_rounds, mean_change, 'o-', linewidth=2, markersize=8, color='#9b59b6')
    ax4.fill_between(change_rounds, mean_change - ci_change, mean_change + ci_change, 
                     alpha=0.3, color='#9b59b6')
    ax4.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax4.set_xlabel('Round', fontsize=12)
    ax4.set_ylabel('Health Change from Previous Round', fontsize=12)
    ax4.set_title('System Health Change by Round', fontsize=14, fontweight='bold')
    ax4.set_xticks(change_rounds)
    ax4.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/5_response_to_health.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 5_response_to_health.png")
    plt.close()
    
    print(f"\n{'='*60}")
    print("RESPONSE TO SYSTEM HEALTH")
    print(f"{'='*60}")
    print(f"Correlation (investment vs health): {np.corrcoef(investments.flatten()[mask], system_health.flatten()[mask])[0,1]:.3f}")
    print(f"Response slope: {slope:.4f}")
    print(f"Mean investment when health high (>15): {np.mean(high_health_inv):.2f}")
    print(f"Mean investment when health low (<10): {np.mean(low_health_inv):.2f}")
    print(f"Starting health: {mean_sh[0]:.2f}")
    print(f"Final health: {mean_sh[-1]:.2f}")


def main():
    """Run all analyses"""
    
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("="*70)
    print("HUMAN BEHAVIOR ANALYSIS")
    print("="*70)
    
    # Load data
    df, invh_cols, invp_cols, nd_cols, sh_cols = load_data()
    
    # Run analyses
    print("\n" + "="*70)
    print("ANALYZING PERFORMANCE...")
    print("="*70)
    analyze_performance(df)
    
    print("\n" + "="*70)
    print("ANALYZING INVESTMENT BY ROUND...")
    print("="*70)
    analyze_investment_by_round(df, invh_cols)
    
    print("\n" + "="*70)
    print("ANALYZING LEARNING DYNAMICS...")
    print("="*70)
    analyze_learning_dynamics(df, invh_cols)
    
    print("\n" + "="*70)
    print("ANALYZING RESPONSE TO TEAMMATES...")
    print("="*70)
    analyze_response_to_teammates(df, invh_cols, invp_cols, nd_cols)
    
    print("\n" + "="*70)
    print("ANALYZING RESPONSE TO SYSTEM HEALTH...")
    print("="*70)
    analyze_response_to_health(df, invh_cols, sh_cols)
    
    print("\n" + "="*70)
    print("✅ ANALYSIS COMPLETE")
    print("="*70)
    print(f"All figures saved to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
