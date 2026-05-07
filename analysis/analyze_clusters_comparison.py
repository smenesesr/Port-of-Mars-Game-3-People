#!/usr/bin/env python3
"""
Cluster comparison analysis - compare the 4 human clusters across all behavioral dimensions
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Paths
HUMAN_DATA = "../data/human/game1_data_only.csv"
CLUSTER_FILE = "../results/cluster_assignments.csv"
OUTPUT_DIR = "../figures"

# Cluster names for better readability
CLUSTER_NAMES = {
    0: "Steady Matchers",
    1: "Aggressive Over-Contributors", 
    2: "Smart Free-Riders",
    3: "Gradual Learners"
}

CLUSTER_COLORS = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']

def load_data():
    """Load clustered data"""
    # Load original data
    df_full = pd.read_csv(HUMAN_DATA)
    
    # Load cluster assignments
    df_clusters = pd.read_csv(CLUSTER_FILE)
    
    # Merge on Game 1 id
    df = df_full.merge(df_clusters[['Game 1 id', 'cluster']], on='Game 1 id', how='inner')
    
    # Game columns
    invh_cols = [f'G1-InvH{i}' for i in range(1, 9)]
    invp_cols = [f'G1-InvP{i}' for i in range(1, 9)]
    nd_cols = [f'G1-ND{i}' for i in range(1, 9)]
    sh_cols = [f'G1-SH{i}' for i in range(1, 9)]
    
    print(f"📊 Loaded {len(df)} participants")
    print(f"Cluster distribution:")
    for c in range(4):
        n = (df['cluster'] == c).sum()
        pct = n / len(df) * 100
        print(f"  Cluster {c} ({CLUSTER_NAMES[c]}): {n} ({pct:.1f}%)")
    
    return df, invh_cols, invp_cols, nd_cols, sh_cols


def compare_performance(df):
    """Figure 1: Performance comparison across clusters"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Failure rate by cluster
    ax1 = axes[0, 0]
    failure_rates = []
    for c in range(4):
        cluster_df = df[df['cluster'] == c]
        failure_rate = (cluster_df['fail-1'] == 1).mean() * 100
        failure_rates.append(failure_rate)
    
    bars = ax1.bar(range(4), failure_rates, color=CLUSTER_COLORS, alpha=0.7, edgecolor='black')
    ax1.set_ylabel('Failure Rate (%)', fontsize=12)
    ax1.set_xlabel('Cluster', fontsize=12)
    ax1.set_title('Failure Rate by Cluster', fontsize=14, fontweight='bold')
    ax1.set_xticks(range(4))
    ax1.set_xticklabels([f'C{i}\n{CLUSTER_NAMES[i]}' for i in range(4)], fontsize=9)
    ax1.grid(alpha=0.3, axis='y')
    
    for bar, rate in zip(bars, failure_rates):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{rate:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 2. Score distribution by cluster
    ax2 = axes[0, 1]
    score_data = [df[df['cluster'] == c]['Points Game 1'].values for c in range(4)]
    bp = ax2.boxplot(score_data, patch_artist=True, widths=0.6)
    
    for patch, color in zip(bp['boxes'], CLUSTER_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax2.set_ylabel('Points', fontsize=12)
    ax2.set_xlabel('Cluster', fontsize=12)
    ax2.set_title('Score Distribution by Cluster', fontsize=14, fontweight='bold')
    ax2.set_xticklabels([f'C{i}\n{CLUSTER_NAMES[i]}' for i in range(4)], fontsize=9)
    ax2.grid(alpha=0.3, axis='y')
    
    # 3. Mean score comparison
    ax3 = axes[1, 0]
    mean_scores = [df[df['cluster'] == c]['Points Game 1'].mean() for c in range(4)]
    std_scores = [df[df['cluster'] == c]['Points Game 1'].std() for c in range(4)]
    
    bars = ax3.bar(range(4), mean_scores, yerr=std_scores, color=CLUSTER_COLORS, 
                   alpha=0.7, edgecolor='black', capsize=5)
    ax3.set_ylabel('Mean Points', fontsize=12)
    ax3.set_xlabel('Cluster', fontsize=12)
    ax3.set_title('Mean Score by Cluster', fontsize=14, fontweight='bold')
    ax3.set_xticks(range(4))
    ax3.set_xticklabels([f'C{i}\n{CLUSTER_NAMES[i]}' for i in range(4)], fontsize=9)
    ax3.grid(alpha=0.3, axis='y')
    
    for bar, score in zip(bars, mean_scores):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{score:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 4. Success rate by cluster
    ax4 = axes[1, 1]
    success_rates = [100 - fr for fr in failure_rates]
    bars = ax4.bar(range(4), success_rates, color=CLUSTER_COLORS, alpha=0.7, edgecolor='black')
    ax4.set_ylabel('Success Rate (%)', fontsize=12)
    ax4.set_xlabel('Cluster', fontsize=12)
    ax4.set_title('Success Rate by Cluster', fontsize=14, fontweight='bold')
    ax4.set_xticks(range(4))
    ax4.set_xticklabels([f'C{i}\n{CLUSTER_NAMES[i]}' for i in range(4)], fontsize=9)
    ax4.set_ylim(0, 100)
    ax4.grid(alpha=0.3, axis='y')
    
    for bar, rate in zip(bars, success_rates):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{rate:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/1_cluster_performance.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 1_cluster_performance.png")
    plt.close()
    
    # Print statistics
    print(f"\n{'='*70}")
    print("PERFORMANCE BY CLUSTER")
    print(f"{'='*70}")
    for c in range(4):
        cluster_df = df[df['cluster'] == c]
        print(f"\nCluster {c} ({CLUSTER_NAMES[c]}):")
        print(f"  Mean score: {mean_scores[c]:.2f} ± {std_scores[c]:.2f}")
        print(f"  Failure rate: {failure_rates[c]:.1f}%")
        print(f"  Success rate: {success_rates[c]:.1f}%")


def compare_investment_by_round(df, invh_cols):
    """Figure 2: Investment patterns by cluster"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    rounds = np.arange(1, 9)
    
    # 1. Mean investment trajectories
    ax1 = axes[0, 0]
    for c in range(4):
        cluster_df = df[df['cluster'] == c]
        investments = cluster_df[invh_cols].values
        mean_inv = investments.mean(axis=0)
        sem_inv = stats.sem(investments, axis=0)
        
        ax1.plot(rounds, mean_inv, 'o-', linewidth=2, markersize=8, 
                color=CLUSTER_COLORS[c], label=f'C{c}', alpha=0.8)
        ax1.fill_between(rounds, mean_inv - sem_inv, mean_inv + sem_inv, 
                        alpha=0.2, color=CLUSTER_COLORS[c])
    
    ax1.set_xlabel('Round', fontsize=12)
    ax1.set_ylabel('Investment', fontsize=12)
    ax1.set_title('Investment Trajectories by Cluster', fontsize=14, fontweight='bold')
    ax1.set_xticks(rounds)
    ax1.legend(fontsize=10, loc='best')
    ax1.grid(alpha=0.3)
    
    # 2. Distribution by round (violin plot for each cluster)
    ax2 = axes[0, 1]
    for c in range(4):
        cluster_df = df[df['cluster'] == c]
        investments = cluster_df[invh_cols].values
        
        # Plot violin for each round
        positions = rounds + c * 0.2 - 0.3
        parts = ax2.violinplot([investments[:, i] for i in range(8)], 
                               positions=positions, widths=0.15, 
                               showmeans=False, showmedians=False)
        
        for pc in parts['bodies']:
            pc.set_facecolor(CLUSTER_COLORS[c])
            pc.set_alpha(0.6)
    
    ax2.set_xlabel('Round', fontsize=12)
    ax2.set_ylabel('Investment', fontsize=12)
    ax2.set_title('Investment Distribution by Round', fontsize=14, fontweight='bold')
    ax2.set_xticks(rounds)
    ax2.grid(alpha=0.3, axis='y')
    
    # 3. Average investment distribution
    ax3 = axes[0, 2]
    avg_inv_data = []
    for c in range(4):
        cluster_df = df[df['cluster'] == c]
        avg_inv = cluster_df[invh_cols].values.mean(axis=1)
        avg_inv_data.append(avg_inv)
    
    bp = ax3.boxplot(avg_inv_data, patch_artist=True, widths=0.6,
                     labels=[f'C{i}' for i in range(4)])
    
    for patch, color in zip(bp['boxes'], CLUSTER_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax3.set_ylabel('Average Investment (all rounds)', fontsize=12)
    ax3.set_xlabel('Cluster', fontsize=12)
    ax3.set_title('Average Investment Distribution', fontsize=14, fontweight='bold')
    ax3.grid(alpha=0.3, axis='y')
    
    # 4. First vs last round comparison
    ax4 = axes[1, 0]
    x = np.arange(4)
    width = 0.35
    
    first_round = [df[df['cluster'] == c]['G1-InvH1'].mean() for c in range(4)]
    last_round = [df[df['cluster'] == c]['G1-InvH8'].mean() for c in range(4)]
    
    bars1 = ax4.bar(x - width/2, first_round, width, label='Round 1', alpha=0.7, edgecolor='black')
    bars2 = ax4.bar(x + width/2, last_round, width, label='Round 8', alpha=0.7, edgecolor='black')
    
    for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
        bar1.set_facecolor(CLUSTER_COLORS[i])
        bar2.set_facecolor(CLUSTER_COLORS[i])
    
    ax4.set_ylabel('Investment', fontsize=12)
    ax4.set_xlabel('Cluster', fontsize=12)
    ax4.set_title('Investment: Round 1 vs Round 8', fontsize=14, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels([f'C{i}' for i in range(4)])
    ax4.legend()
    ax4.grid(alpha=0.3, axis='y')
    
    # 5. Investment variance by round
    ax5 = axes[1, 1]
    for c in range(4):
        cluster_df = df[df['cluster'] == c]
        investments = cluster_df[invh_cols].values
        var_by_round = investments.var(axis=0)
        ax5.plot(rounds, var_by_round, 'o-', linewidth=2, markersize=6,
                color=CLUSTER_COLORS[c], label=f'C{c}', alpha=0.8)
    
    ax5.set_xlabel('Round', fontsize=12)
    ax5.set_ylabel('Variance', fontsize=12)
    ax5.set_title('Investment Variance by Round', fontsize=14, fontweight='bold')
    ax5.set_xticks(rounds)
    ax5.legend(fontsize=10)
    ax5.grid(alpha=0.3)
    
    # 6. Heatmap comparison (sample trajectories)
    ax6 = axes[1, 2]
    
    # Sample 25 from each cluster
    sample_data = []
    for c in range(4):
        cluster_df = df[df['cluster'] == c]
        investments = cluster_df[invh_cols].values
        n_sample = min(25, len(investments))
        sample_idx = np.random.choice(len(investments), n_sample, replace=False)
        sample_data.append(investments[sample_idx])
    
    combined_sample = np.vstack(sample_data)
    im = ax6.imshow(combined_sample, aspect='auto', cmap='YlOrRd', interpolation='nearest')
    
    # Add cluster boundaries
    for i in range(1, 4):
        ax6.axhline(i * 25 - 0.5, color='black', linewidth=2)
    
    ax6.set_xlabel('Round', fontsize=12)
    ax6.set_ylabel('Participant (25 per cluster)', fontsize=12)
    ax6.set_title('Investment Trajectories (Sample)', fontsize=14, fontweight='bold')
    ax6.set_xticks(np.arange(8))
    ax6.set_xticklabels(rounds)
    ax6.set_yticks([12, 37, 62, 87])
    ax6.set_yticklabels(['C0', 'C1', 'C2', 'C3'])
    plt.colorbar(im, ax=ax6, label='Investment')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/2_cluster_investment.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 2_cluster_investment.png")
    plt.close()
    
    # Print statistics
    print(f"\n{'='*70}")
    print("INVESTMENT BY CLUSTER")
    print(f"{'='*70}")
    for c in range(4):
        cluster_df = df[df['cluster'] == c]
        investments = cluster_df[invh_cols].values
        print(f"\nCluster {c} ({CLUSTER_NAMES[c]}):")
        print(f"  Average investment: {investments.mean():.2f} ± {investments.std():.2f}")
        print(f"  Round 1: {first_round[c]:.2f}")
        print(f"  Round 8: {last_round[c]:.2f}")
        print(f"  Change: {last_round[c] - first_round[c]:+.2f}")
        print(f"  Variance: {investments.var():.2f}")


def compare_learning(df, invh_cols):
    """Figure 3: Learning dynamics by cluster"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    rounds = np.arange(1, 9)
    
    # Calculate learning metrics for each cluster
    all_slopes = []
    all_learning = []
    
    for c in range(4):
        cluster_df = df[df['cluster'] == c]
        investments = cluster_df[invh_cols].values
        
        # Calculate slopes
        slopes = []
        for inv in investments:
            slope, _ = np.polyfit(rounds, inv, 1)
            slopes.append(slope)
        all_slopes.append(slopes)
        
        # Calculate learning (2nd half - 1st half)
        first_half = investments[:, :4].mean(axis=1)
        second_half = investments[:, 4:].mean(axis=1)
        learning = second_half - first_half
        all_learning.append(learning)
    
    # 1. Learning slope distribution
    ax1 = axes[0, 0]
    positions = [1, 2, 3, 4]
    bp = ax1.boxplot(all_slopes, positions=positions, patch_artist=True, widths=0.6)
    
    for patch, color in zip(bp['boxes'], CLUSTER_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax1.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax1.set_ylabel('Learning Slope (per round)', fontsize=12)
    ax1.set_xlabel('Cluster', fontsize=12)
    ax1.set_title('Learning Slope by Cluster', fontsize=14, fontweight='bold')
    ax1.set_xticklabels([f'C{i}' for i in range(4)])
    ax1.grid(alpha=0.3, axis='y')
    
    # 2. Mean learning slope
    ax2 = axes[0, 1]
    mean_slopes = [np.mean(slopes) for slopes in all_slopes]
    std_slopes = [np.std(slopes) for slopes in all_slopes]
    
    bars = ax2.bar(range(4), mean_slopes, yerr=std_slopes, color=CLUSTER_COLORS,
                   alpha=0.7, edgecolor='black', capsize=5)
    ax2.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax2.set_ylabel('Mean Slope', fontsize=12)
    ax2.set_xlabel('Cluster', fontsize=12)
    ax2.set_title('Mean Learning Slope by Cluster', fontsize=14, fontweight='bold')
    ax2.set_xticks(range(4))
    ax2.set_xticklabels([f'C{i}' for i in range(4)])
    ax2.grid(alpha=0.3, axis='y')
    
    for bar, slope in zip(bars, mean_slopes):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{slope:+.3f}', ha='center', va='bottom' if height > 0 else 'top', 
                fontsize=10, fontweight='bold')
    
    # 3. Learning categories by cluster
    ax3 = axes[1, 0]
    x = np.arange(4)
    width = 0.25
    
    increasers = [np.sum(np.array(slopes) > 0.1) / len(slopes) * 100 for slopes in all_slopes]
    stable = [np.sum((np.array(slopes) >= -0.1) & (np.array(slopes) <= 0.1)) / len(slopes) * 100 for slopes in all_slopes]
    decreasers = [np.sum(np.array(slopes) < -0.1) / len(slopes) * 100 for slopes in all_slopes]
    
    bars1 = ax3.bar(x - width, increasers, width, label='Increasers', color='#2ecc71', alpha=0.7, edgecolor='black')
    bars2 = ax3.bar(x, stable, width, label='Stable', color='#f39c12', alpha=0.7, edgecolor='black')
    bars3 = ax3.bar(x + width, decreasers, width, label='Decreasers', color='#e74c3c', alpha=0.7, edgecolor='black')
    
    ax3.set_ylabel('Percentage (%)', fontsize=12)
    ax3.set_xlabel('Cluster', fontsize=12)
    ax3.set_title('Learning Categories by Cluster', fontsize=14, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels([f'C{i}' for i in range(4)])
    ax3.legend()
    ax3.grid(alpha=0.3, axis='y')
    
    # 4. Investment change (2nd - 1st half)
    ax4 = axes[1, 1]
    mean_learning = [np.mean(learn) for learn in all_learning]
    std_learning = [np.std(learn) for learn in all_learning]
    
    bars = ax4.bar(range(4), mean_learning, yerr=std_learning, color=CLUSTER_COLORS,
                   alpha=0.7, edgecolor='black', capsize=5)
    ax4.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax4.set_ylabel('Investment Change (2nd - 1st half)', fontsize=12)
    ax4.set_xlabel('Cluster', fontsize=12)
    ax4.set_title('Learning: Investment Change by Cluster', fontsize=14, fontweight='bold')
    ax4.set_xticks(range(4))
    ax4.set_xticklabels([f'C{i}' for i in range(4)])
    ax4.grid(alpha=0.3, axis='y')
    
    for bar, learn in zip(bars, mean_learning):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{learn:+.2f}', ha='center', va='bottom' if height > 0 else 'top',
                fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/3_cluster_learning.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 3_cluster_learning.png")
    plt.close()
    
    print(f"\n{'='*70}")
    print("LEARNING BY CLUSTER")
    print(f"{'='*70}")
    for c in range(4):
        print(f"\nCluster {c} ({CLUSTER_NAMES[c]}):")
        print(f"  Mean slope: {mean_slopes[c]:+.3f}")
        print(f"  Mean learning: {mean_learning[c]:+.2f}")
        print(f"  Increasers: {increasers[c]:.1f}%")
        print(f"  Stable: {stable[c]:.1f}%")
        print(f"  Decreasers: {decreasers[c]:.1f}%")


def compare_teammate_response(df, invh_cols, invp_cols, nd_cols):
    """Figure 4: Response to teammates by cluster"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    rounds = np.arange(1, 9)
    
    # 1. Neighbor difference trajectories
    ax1 = axes[0, 0]
    for c in range(4):
        cluster_df = df[df['cluster'] == c]
        nd = cluster_df[nd_cols].values
        mean_nd = nd.mean(axis=0)
        sem_nd = stats.sem(nd, axis=0)
        
        ax1.plot(rounds, mean_nd, 'o-', linewidth=2, markersize=8,
                color=CLUSTER_COLORS[c], label=f'C{c}', alpha=0.8)
        ax1.fill_between(rounds, mean_nd - sem_nd, mean_nd + sem_nd,
                        alpha=0.2, color=CLUSTER_COLORS[c])
    
    ax1.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax1.set_xlabel('Round', fontsize=12)
    ax1.set_ylabel('Neighbor Difference (Own - Partners)', fontsize=12)
    ax1.set_title('Neighbor Difference by Cluster', fontsize=14, fontweight='bold')
    ax1.set_xticks(rounds)
    ax1.legend(fontsize=10, loc='best')
    ax1.grid(alpha=0.3)
    
    # 2. Scatter: Own vs Partner investment
    ax2 = axes[0, 1]
    for c in range(4):
        cluster_df = df[df['cluster'] == c]
        own = cluster_df[invh_cols].values.flatten()
        partners = cluster_df[invp_cols].values.flatten()
        mask = ~np.isnan(own) & ~np.isnan(partners)
        
        ax2.scatter(partners[mask][::10], own[mask][::10], alpha=0.4, s=20,
                   color=CLUSTER_COLORS[c], label=f'C{c}')
    
    ax2.plot([0, 10], [0, 10], 'k--', linewidth=2, alpha=0.5, label='Perfect match')
    ax2.set_xlabel("Partners' Investment", fontsize=12)
    ax2.set_ylabel('Own Investment', fontsize=12)
    ax2.set_title('Response to Partners', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(alpha=0.3)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    
    # 3. Neighbor difference distribution
    ax3 = axes[0, 2]
    nd_data = []
    for c in range(4):
        cluster_df = df[df['cluster'] == c]
        nd = cluster_df[nd_cols].values.mean(axis=1)
        nd_data.append(nd)
    
    bp = ax3.boxplot(nd_data, patch_artist=True, widths=0.6,
                     labels=[f'C{i}' for i in range(4)])
    
    for patch, color in zip(bp['boxes'], CLUSTER_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax3.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax3.set_ylabel('Average Neighbor Difference', fontsize=12)
    ax3.set_xlabel('Cluster', fontsize=12)
    ax3.set_title('Neighbor Difference Distribution', fontsize=14, fontweight='bold')
    ax3.grid(alpha=0.3, axis='y')
    
    # 4. Correlation with partners
    ax4 = axes[1, 0]
    correlations = []
    for c in range(4):
        cluster_df = df[df['cluster'] == c]
        own = cluster_df[invh_cols].values.flatten()
        partners = cluster_df[invp_cols].values.flatten()
        mask = ~np.isnan(own) & ~np.isnan(partners)
        corr = np.corrcoef(own[mask], partners[mask])[0, 1]
        correlations.append(corr)
    
    bars = ax4.bar(range(4), correlations, color=CLUSTER_COLORS, alpha=0.7, edgecolor='black')
    ax4.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax4.set_ylabel('Correlation (Own vs Partners)', fontsize=12)
    ax4.set_xlabel('Cluster', fontsize=12)
    ax4.set_title('Response to Partners Correlation', fontsize=14, fontweight='bold')
    ax4.set_xticks(range(4))
    ax4.set_xticklabels([f'C{i}' for i in range(4)])
    ax4.set_ylim(-1, 1)
    ax4.grid(alpha=0.3, axis='y')
    
    for bar, corr in zip(bars, correlations):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{corr:+.2f}', ha='center', va='bottom' if height > 0 else 'top',
                fontsize=10, fontweight='bold')
    
    # 5. Partners' investment trajectories
    ax5 = axes[1, 1]
    for c in range(4):
        cluster_df = df[df['cluster'] == c]
        partners = cluster_df[invp_cols].values
        mean_partners = partners.mean(axis=0)
        sem_partners = stats.sem(partners, axis=0)
        
        ax5.plot(rounds, mean_partners, 'o-', linewidth=2, markersize=8,
                color=CLUSTER_COLORS[c], label=f'C{c}', alpha=0.8)
        ax5.fill_between(rounds, mean_partners - sem_partners, mean_partners + sem_partners,
                        alpha=0.2, color=CLUSTER_COLORS[c])
    
    ax5.set_xlabel('Round', fontsize=12)
    ax5.set_ylabel("Partners' Investment", fontsize=12)
    ax5.set_title("Partners' Investment by Cluster", fontsize=14, fontweight='bold')
    ax5.set_xticks(rounds)
    ax5.legend(fontsize=10)
    ax5.grid(alpha=0.3)
    
    # 6. Response categories
    ax6 = axes[1, 2]
    
    # Calculate response categories for each cluster
    categories_data = []
    for c in range(4):
        cluster_df = df[df['cluster'] == c]
        nd = cluster_df[nd_cols].values
        avg_nd = nd.mean(axis=1)
        
        free_riders = (avg_nd < -0.5).sum() / len(avg_nd) * 100
        matchers = ((avg_nd >= -0.5) & (avg_nd <= 0.5)).sum() / len(avg_nd) * 100
        over_contrib = (avg_nd > 0.5).sum() / len(avg_nd) * 100
        
        categories_data.append([free_riders, matchers, over_contrib])
    
    categories_data = np.array(categories_data).T
    x = np.arange(4)
    width = 0.25
    
    bars1 = ax6.bar(x - width, categories_data[0], width, label='Free-riders', 
                    color='#e74c3c', alpha=0.7, edgecolor='black')
    bars2 = ax6.bar(x, categories_data[1], width, label='Matchers',
                    color='#f39c12', alpha=0.7, edgecolor='black')
    bars3 = ax6.bar(x + width, categories_data[2], width, label='Over-contributors',
                    color='#2ecc71', alpha=0.7, edgecolor='black')
    
    ax6.set_ylabel('Percentage (%)', fontsize=12)
    ax6.set_xlabel('Cluster', fontsize=12)
    ax6.set_title('Response Categories by Cluster', fontsize=14, fontweight='bold')
    ax6.set_xticks(x)
    ax6.set_xticklabels([f'C{i}' for i in range(4)])
    ax6.legend()
    ax6.grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/4_cluster_teammates.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 4_cluster_teammates.png")
    plt.close()
    
    # Print statistics
    print(f"\n{'='*70}")
    print("TEAMMATE RESPONSE BY CLUSTER")
    print(f"{'='*70}")
    for c in range(4):
        cluster_df = df[df['cluster'] == c]
        nd = cluster_df[nd_cols].values
        partners = cluster_df[invp_cols].values
        
        print(f"\nCluster {c} ({CLUSTER_NAMES[c]}):")
        print(f"  Avg neighbor difference: {nd.mean():+.2f} ± {nd.std():.2f}")
        print(f"  Correlation with partners: {correlations[c]:+.2f}")
        print(f"  Partners' avg investment: {partners.mean():.2f}")
        print(f"  Free-riders: {categories_data[0][c]:.1f}%")
        print(f"  Matchers: {categories_data[1][c]:.1f}%")
        print(f"  Over-contributors: {categories_data[2][c]:.1f}%")


def compare_health_response(df, invh_cols, sh_cols):
    """Figure 5: Response to system health by cluster"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    rounds = np.arange(1, 9)
    
    # 1. System health trajectories
    ax1 = axes[0, 0]
    for c in range(4):
        cluster_df = df[df['cluster'] == c]
        sh = cluster_df[sh_cols].values
        mean_sh = sh.mean(axis=0)
        sem_sh = stats.sem(sh, axis=0)
        
        ax1.plot(rounds, mean_sh, 'o-', linewidth=2, markersize=8,
                color=CLUSTER_COLORS[c], label=f'C{c}: {CLUSTER_NAMES[c]}', alpha=0.8)
        ax1.fill_between(rounds, mean_sh - sem_sh, mean_sh + sem_sh,
                        alpha=0.2, color=CLUSTER_COLORS[c])
    
    ax1.set_xlabel('Round', fontsize=12)
    ax1.set_ylabel('System Health', fontsize=12)
    ax1.set_title('System Health by Cluster', fontsize=14, fontweight='bold')
    ax1.set_xticks(rounds)
    ax1.legend(fontsize=9, loc='best')
    ax1.grid(alpha=0.3)
    
    # 2. Final system health
    ax2 = axes[0, 1]
    final_health = []
    for c in range(4):
        cluster_df = df[df['cluster'] == c]
        fh = cluster_df['G1-SH8'].mean()
        final_health.append(fh)
    
    bars = ax2.bar(range(4), final_health, color=CLUSTER_COLORS, alpha=0.7, edgecolor='black')
    ax2.set_ylabel('Final System Health (Round 8)', fontsize=12)
    ax2.set_xlabel('Cluster', fontsize=12)
    ax2.set_title('Final System Health by Cluster', fontsize=14, fontweight='bold')
    ax2.set_xticks(range(4))
    ax2.set_xticklabels([f'C{i}' for i in range(4)])
    ax2.grid(alpha=0.3, axis='y')
    
    for bar, health in zip(bars, final_health):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{health:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 3. Health decline rate
    ax3 = axes[1, 0]
    health_decline = []
    for c in range(4):
        cluster_df = df[df['cluster'] == c]
        initial = cluster_df['G1-SH1'].mean()
        final = cluster_df['G1-SH8'].mean()
        decline = initial - final
        health_decline.append(decline)
    
    bars = ax3.bar(range(4), health_decline, color=CLUSTER_COLORS, alpha=0.7, edgecolor='black')
    ax3.set_ylabel('Health Decline (Round 1 - Round 8)', fontsize=12)
    ax3.set_xlabel('Cluster', fontsize=12)
    ax3.set_title('System Health Decline by Cluster', fontsize=14, fontweight='bold')
    ax3.set_xticks(range(4))
    ax3.set_xticklabels([f'C{i}' for i in range(4)])
    ax3.grid(alpha=0.3, axis='y')
    
    for bar, decline in zip(bars, health_decline):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{decline:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 4. Correlation between investment and health
    ax4 = axes[1, 1]
    correlations = []
    for c in range(4):
        cluster_df = df[df['cluster'] == c]
        inv = cluster_df[invh_cols].values.flatten()
        health = cluster_df[sh_cols].values.flatten()
        mask = ~np.isnan(inv) & ~np.isnan(health)
        corr = np.corrcoef(inv[mask], health[mask])[0, 1]
        correlations.append(corr)
    
    bars = ax4.bar(range(4), correlations, color=CLUSTER_COLORS, alpha=0.7, edgecolor='black')
    ax4.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax4.set_ylabel('Correlation (Investment vs Health)', fontsize=12)
    ax4.set_xlabel('Cluster', fontsize=12)
    ax4.set_title('Response to Health by Cluster', fontsize=14, fontweight='bold')
    ax4.set_xticks(range(4))
    ax4.set_xticklabels([f'C{i}' for i in range(4)])
    ax4.set_ylim(-1, 1)
    ax4.grid(alpha=0.3, axis='y')
    
    for bar, corr in zip(bars, correlations):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{corr:+.2f}', ha='center', va='bottom' if height > 0 else 'top',
                fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/5_cluster_health.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 5_cluster_health.png")
    plt.close()
    
    print(f"\n{'='*70}")
    print("HEALTH RESPONSE BY CLUSTER")
    print(f"{'='*70}")
    for c in range(4):
        print(f"\nCluster {c} ({CLUSTER_NAMES[c]}):")
        print(f"  Final health: {final_health[c]:.1f}")
        print(f"  Health decline: {health_decline[c]:.1f}")
        print(f"  Correlation (inv vs health): {correlations[c]:+.2f}")


def main():
    """Run all cluster comparisons"""
    
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("="*70)
    print("CLUSTER COMPARISON ANALYSIS")
    print("="*70)
    
    # Load data
    df, invh_cols, invp_cols, nd_cols, sh_cols = load_data()
    
    # Run comparisons
    print("\n" + "="*70)
    print("COMPARING PERFORMANCE...")
    print("="*70)
    compare_performance(df)
    
    print("\n" + "="*70)
    print("COMPARING INVESTMENT PATTERNS...")
    print("="*70)
    compare_investment_by_round(df, invh_cols)
    
    print("\n" + "="*70)
    print("COMPARING LEARNING...")
    print("="*70)
    compare_learning(df, invh_cols)
    
    print("\n" + "="*70)
    print("COMPARING TEAMMATE RESPONSE...")
    print("="*70)
    compare_teammate_response(df, invh_cols, invp_cols, nd_cols)
    
    print("\n" + "="*70)
    print("COMPARING HEALTH RESPONSE...")
    print("="*70)
    compare_health_response(df, invh_cols, sh_cols)
    
    print("\n" + "="*70)
    print("✅ ANALYSIS COMPLETE")
    print("="*70)
    print(f"Figures saved to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
