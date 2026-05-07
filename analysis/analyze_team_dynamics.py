#!/usr/bin/env python3
"""
Team-Level Dynamics Analysis
Analyze group-level patterns and correlations with individual characteristics
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import pearsonr, spearmanr

# Paths
HUMAN_DATA = "../data/human/game1_data_only.csv"
OUTPUT_DIR = "../figures"

def load_data():
    """Load and prepare data"""
    df = pd.read_csv(HUMAN_DATA)
    
    # Clean numeric columns
    df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
    df['risk taking'] = pd.to_numeric(df['risk taking'], errors='coerce')
    df['degrees'] = pd.to_numeric(df['degrees'], errors='coerce')  # SVO
    df['Points Game 1'] = pd.to_numeric(df['Points Game 1'], errors='coerce')
    df['fail-1'] = pd.to_numeric(df['fail-1'], errors='coerce')
    
    # Game columns
    invh_cols = [f'G1-InvH{i}' for i in range(1, 9)]
    invp_cols = [f'G1-InvP{i}' for i in range(1, 9)]
    nd_cols = [f'G1-ND{i}' for i in range(1, 9)]
    sh_cols = [f'G1-SH{i}' for i in range(1, 9)]
    
    # Keep complete data
    required_cols = ['Age', 'Sex', 'risk taking', 'degrees', 'Points Game 1', 'fail-1', 'Game 1 id'] + invh_cols + invp_cols + nd_cols + sh_cols
    df_clean = df.dropna(subset=required_cols).copy()
    
    # Create sex binary
    df_clean['Sex_Male'] = (df_clean['Sex'] == 'Male').astype(int)
    
    print(f"📊 Loaded {len(df_clean)} participants with complete data")
    
    return df_clean, invh_cols, invp_cols, nd_cols, sh_cols


def analyze_team_composition(df):
    """Figure 1: Team-level patterns and group dynamics"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Group by Game 1 id to get team-level data
    team_data = df.groupby('Game 1 id').agg({
        'G1-InvH1': 'mean',
        'G1-InvH8': 'mean',
        'G1-SH1': 'first',
        'G1-SH8': 'first',
        'Points Game 1': 'mean',
        'fail-1': 'first',
        'Age': 'mean',
        'risk taking': 'mean',
        'degrees': 'mean',
        'Sex_Male': 'mean'
    }).reset_index()
    
    # Calculate team investment change
    team_data['inv_change'] = team_data['G1-InvH8'] - team_data['G1-InvH1']
    team_data['health_decline'] = team_data['G1-SH1'] - team_data['G1-SH8']
    
    # 1. Team average investment vs team score
    ax1 = axes[0, 0]
    team_avg_inv = df.groupby('Game 1 id')[[f'G1-InvH{i}' for i in range(1, 9)]].mean().mean(axis=1).values
    team_scores = df.groupby('Game 1 id')['Points Game 1'].mean().values
    
    ax1.scatter(team_avg_inv, team_scores, alpha=0.5, s=50, color='#3498db')
    
    # Add regression line
    mask = ~np.isnan(team_avg_inv) & ~np.isnan(team_scores)
    if mask.sum() > 0:
        slope, intercept = np.polyfit(team_avg_inv[mask], team_scores[mask], 1)
        x_line = np.linspace(team_avg_inv[mask].min(), team_avg_inv[mask].max(), 100)
        corr = np.corrcoef(team_avg_inv[mask], team_scores[mask])[0,1]
        ax1.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2,
                label=f'r={corr:.3f}')
    
    ax1.set_xlabel('Team Average Investment', fontsize=12)
    ax1.set_ylabel('Team Average Score', fontsize=12)
    ax1.set_title('Team Investment vs Performance', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # 2. Team investment change vs health decline
    ax2 = axes[0, 1]
    ax2.scatter(team_data['inv_change'], team_data['health_decline'], 
               alpha=0.5, s=50, color='#e74c3c')
    
    mask = ~np.isnan(team_data['inv_change']) & ~np.isnan(team_data['health_decline'])
    if mask.sum() > 0:
        slope, intercept = np.polyfit(team_data['inv_change'][mask], 
                                      team_data['health_decline'][mask], 1)
        x_line = np.linspace(team_data['inv_change'].min(), team_data['inv_change'].max(), 100)
        ax2.plot(x_line, slope * x_line + intercept, 'b-', linewidth=2,
                label=f'r={np.corrcoef(team_data["inv_change"][mask], team_data["health_decline"][mask])[0,1]:.3f}')
    
    ax2.set_xlabel('Team Investment Change (R8 - R1)', fontsize=12)
    ax2.set_ylabel('System Health Decline', fontsize=12)
    ax2.set_title('Learning vs System Health', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    # 3. Team diversity (std of investments) vs performance
    ax3 = axes[0, 2]
    team_diversity = df.groupby('Game 1 id')[[f'G1-InvH{i}' for i in range(1, 9)]].std().mean(axis=1).values
    
    ax3.scatter(team_diversity, team_scores, alpha=0.5, s=50, color='#2ecc71')
    
    mask = ~np.isnan(team_diversity) & ~np.isnan(team_scores)
    if mask.sum() > 0:
        slope, intercept = np.polyfit(team_diversity[mask], team_scores[mask], 1)
        x_line = np.linspace(team_diversity[mask].min(), team_diversity[mask].max(), 100)
        corr = np.corrcoef(team_diversity[mask], team_scores[mask])[0,1]
        ax3.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2,
                label=f'r={corr:.3f}')
    
    ax3.set_xlabel('Team Investment Diversity (Std)', fontsize=12)
    ax3.set_ylabel('Team Average Score', fontsize=12)
    ax3.set_title('Team Diversity vs Performance', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(alpha=0.3)
    
    # 4. Success vs failure teams
    ax4 = axes[1, 0]
    success_teams = team_data[team_data['fail-1'] == 0]
    failure_teams = team_data[team_data['fail-1'] == 1]
    
    metrics = ['G1-InvH1', 'G1-InvH8', 'inv_change']
    x = np.arange(len(metrics))
    width = 0.35
    
    success_vals = [success_teams['G1-InvH1'].mean(), 
                   success_teams['G1-InvH8'].mean(),
                   success_teams['inv_change'].mean()]
    failure_vals = [failure_teams['G1-InvH1'].mean(), 
                   failure_teams['G1-InvH8'].mean(),
                   failure_teams['inv_change'].mean()]
    
    bars1 = ax4.bar(x - width/2, success_vals, width, label='Success', 
                   color='#2ecc71', alpha=0.7, edgecolor='black')
    bars2 = ax4.bar(x + width/2, failure_vals, width, label='Failure',
                   color='#e74c3c', alpha=0.7, edgecolor='black')
    
    ax4.set_ylabel('Investment', fontsize=12)
    ax4.set_title('Success vs Failure Teams', fontsize=14, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels(['Round 1', 'Round 8', 'Change'])
    ax4.legend()
    ax4.grid(alpha=0.3, axis='y')
    
    # 5. Team coordination (correlation between members)
    ax5 = axes[1, 1]
    
    # Calculate within-team correlation
    team_correlations = []
    for game_id in df['Game 1 id'].unique():
        team = df[df['Game 1 id'] == game_id]
        if len(team) >= 2:
            invs = team[[f'G1-InvH{i}' for i in range(1, 9)]].values
            if len(invs) >= 2:
                # Correlation between team members' trajectories
                corr_matrix = np.corrcoef(invs)
                # Average off-diagonal correlations
                mask = ~np.eye(len(corr_matrix), dtype=bool)
                avg_corr = corr_matrix[mask].mean()
                team_correlations.append(avg_corr)
    
    ax5.hist(team_correlations, bins=30, color='#9b59b6', alpha=0.7, edgecolor='black')
    ax5.axvline(np.mean(team_correlations), color='red', linestyle='--', linewidth=2,
               label=f'Mean: {np.mean(team_correlations):.3f}')
    ax5.set_xlabel('Within-Team Correlation', fontsize=12)
    ax5.set_ylabel('Frequency', fontsize=12)
    ax5.set_title('Team Coordination', fontsize=14, fontweight='bold')
    ax5.legend()
    ax5.grid(alpha=0.3)
    
    # 6. Team size distribution
    ax6 = axes[1, 2]
    team_sizes = df.groupby('Game 1 id').size()
    
    size_counts = team_sizes.value_counts().sort_index()
    ax6.bar(size_counts.index, size_counts.values, color='#f39c12', alpha=0.7, edgecolor='black')
    ax6.set_xlabel('Team Size', fontsize=12)
    ax6.set_ylabel('Number of Teams', fontsize=12)
    ax6.set_title('Team Size Distribution', fontsize=14, fontweight='bold')
    ax6.grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/1_team_dynamics.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 1_team_dynamics.png")
    plt.close()
    
    # Print statistics
    print(f"\n{'='*70}")
    print("TEAM-LEVEL STATISTICS")
    print(f"{'='*70}")
    print(f"Number of teams: {len(team_data)}")
    print(f"Average team size: {team_sizes.mean():.2f}")
    if mask.sum() > 0:
        print(f"Team investment vs score correlation: {corr:.3f}")
    mask2 = ~np.isnan(team_diversity) & ~np.isnan(team_scores)
    if mask2.sum() > 0:
        corr2 = np.corrcoef(team_diversity[mask2], team_scores[mask2])[0,1]
        print(f"Team diversity vs score correlation: {corr2:.3f}")
    print(f"Average within-team correlation: {np.mean(team_correlations):.3f}")
    print(f"Success teams avg investment: {success_teams['G1-InvH8'].mean():.2f}")
    print(f"Failure teams avg investment: {failure_teams['G1-InvH8'].mean():.2f}")


def analyze_individual_correlations(df, invh_cols):
    """Figure 2: Correlations with age, sex, risk, and SVO"""
    
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    
    # Calculate key metrics
    df['avg_investment'] = df[invh_cols].mean(axis=1)
    df['inv_change'] = df['G1-InvH8'] - df['G1-InvH1']
    df['learning_slope'] = df[invh_cols].apply(
        lambda row: np.polyfit(np.arange(1, 9), row.values, 1)[0], axis=1
    )
    
    variables = ['Age', 'Sex_Male', 'risk taking', 'degrees']
    var_names = ['Age', 'Sex (Male=1)', 'Risk Taking', 'SVO (degrees)']
    
    # Row 1: Correlations with average investment
    for i, (var, name) in enumerate(zip(variables, var_names)):
        ax = axes[0, i]
        
        mask = ~np.isnan(df[var]) & ~np.isnan(df['avg_investment'])
        x = df[var][mask]
        y = df['avg_investment'][mask]
        
        if var == 'Sex_Male':
            # Boxplot for binary variable
            male_inv = df[df['Sex_Male'] == 1]['avg_investment']
            female_inv = df[df['Sex_Male'] == 0]['avg_investment']
            bp = ax.boxplot([female_inv, male_inv], labels=['Female', 'Male'],
                           patch_artist=True, widths=0.6)
            bp['boxes'][0].set_facecolor('#e74c3c')
            bp['boxes'][1].set_facecolor('#3498db')
            ax.set_ylabel('Average Investment', fontsize=11)
            
            # T-test
            t_stat, p_val = stats.ttest_ind(female_inv, male_inv)
            ax.set_title(f'{name} vs Investment\np={p_val:.4f}', fontsize=12, fontweight='bold')
        else:
            # Scatter plot for continuous variables
            ax.scatter(x, y, alpha=0.4, s=30, color='#3498db')
            
            # Regression line
            slope, intercept = np.polyfit(x, y, 1)
            x_line = np.linspace(x.min(), x.max(), 100)
            corr, p_val = pearsonr(x, y)
            ax.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2)
            
            ax.set_xlabel(name, fontsize=11)
            ax.set_ylabel('Average Investment', fontsize=11)
            ax.set_title(f'{name} vs Investment\nr={corr:.3f}, p={p_val:.4f}', 
                        fontsize=12, fontweight='bold')
        
        ax.grid(alpha=0.3)
    
    # Row 2: Correlations with score
    for i, (var, name) in enumerate(zip(variables, var_names)):
        ax = axes[1, i]
        
        mask = ~np.isnan(df[var]) & ~np.isnan(df['Points Game 1'])
        x = df[var][mask]
        y = df['Points Game 1'][mask]
        
        if var == 'Sex_Male':
            # Boxplot for binary variable
            male_score = df[df['Sex_Male'] == 1]['Points Game 1']
            female_score = df[df['Sex_Male'] == 0]['Points Game 1']
            bp = ax.boxplot([female_score, male_score], labels=['Female', 'Male'],
                           patch_artist=True, widths=0.6)
            bp['boxes'][0].set_facecolor('#e74c3c')
            bp['boxes'][1].set_facecolor('#3498db')
            ax.set_ylabel('Score', fontsize=11)
            
            # T-test
            t_stat, p_val = stats.ttest_ind(female_score, male_score)
            ax.set_title(f'{name} vs Score\np={p_val:.4f}', fontsize=12, fontweight='bold')
        else:
            # Scatter plot for continuous variables
            ax.scatter(x, y, alpha=0.4, s=30, color='#2ecc71')
            
            # Regression line
            slope, intercept = np.polyfit(x, y, 1)
            x_line = np.linspace(x.min(), x.max(), 100)
            corr, p_val = pearsonr(x, y)
            ax.plot(x_line, slope * x_line + intercept, 'r-', linewidth=2)
            
            ax.set_xlabel(name, fontsize=11)
            ax.set_ylabel('Score', fontsize=11)
            ax.set_title(f'{name} vs Score\nr={corr:.3f}, p={p_val:.4f}', 
                        fontsize=12, fontweight='bold')
        
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/2_individual_correlations.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 2_individual_correlations.png")
    plt.close()
    
    # Print correlation matrix
    print(f"\n{'='*70}")
    print("CORRELATION MATRIX")
    print(f"{'='*70}")
    
    corr_vars = ['avg_investment', 'Points Game 1', 'inv_change', 'learning_slope', 
                 'Age', 'Sex_Male', 'risk taking', 'degrees']
    corr_matrix = df[corr_vars].corr()
    
    print("\nPearson Correlations:")
    print(corr_matrix.round(3))


def analyze_learning_by_demographics(df, invh_cols):
    """Figure 3: Learning patterns by demographics"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    rounds = np.arange(1, 9)
    
    # Calculate learning slope
    df['learning_slope'] = df[invh_cols].apply(
        lambda row: np.polyfit(rounds, row.values, 1)[0], axis=1
    )
    
    # 1. Learning by age groups
    ax1 = axes[0, 0]
    age_bins = [0, 30, 40, 50, 100]
    age_labels = ['<30', '30-40', '40-50', '50+']
    df['age_group'] = pd.cut(df['Age'], bins=age_bins, labels=age_labels)
    
    for age_group in age_labels:
        group_df = df[df['age_group'] == age_group]
        if len(group_df) > 0:
            investments = group_df[invh_cols].values
            mean_inv = investments.mean(axis=0)
            sem_inv = stats.sem(investments, axis=0)
            
            ax1.plot(rounds, mean_inv, 'o-', linewidth=2, markersize=6,
                    label=f'{age_group} (n={len(group_df)})', alpha=0.8)
            ax1.fill_between(rounds, mean_inv - sem_inv, mean_inv + sem_inv, alpha=0.2)
    
    ax1.set_xlabel('Round', fontsize=12)
    ax1.set_ylabel('Investment', fontsize=12)
    ax1.set_title('Investment Trajectories by Age', fontsize=14, fontweight='bold')
    ax1.set_xticks(rounds)
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # 2. Learning by sex
    ax2 = axes[0, 1]
    for sex, label, color in [(0, 'Female', '#e74c3c'), (1, 'Male', '#3498db')]:
        group_df = df[df['Sex_Male'] == sex]
        investments = group_df[invh_cols].values
        mean_inv = investments.mean(axis=0)
        sem_inv = stats.sem(investments, axis=0)
        
        ax2.plot(rounds, mean_inv, 'o-', linewidth=2, markersize=8,
                label=f'{label} (n={len(group_df)})', color=color, alpha=0.8)
        ax2.fill_between(rounds, mean_inv - sem_inv, mean_inv + sem_inv, 
                        alpha=0.2, color=color)
    
    ax2.set_xlabel('Round', fontsize=12)
    ax2.set_ylabel('Investment', fontsize=12)
    ax2.set_title('Investment Trajectories by Sex', fontsize=14, fontweight='bold')
    ax2.set_xticks(rounds)
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    # 3. Learning by risk groups
    ax3 = axes[1, 0]
    risk_bins = [0, 4, 7, 11]
    risk_labels = ['Low Risk', 'Medium Risk', 'High Risk']
    df['risk_group'] = pd.cut(df['risk taking'], bins=risk_bins, labels=risk_labels)
    
    colors = ['#e74c3c', '#f39c12', '#2ecc71']
    for risk_group, color in zip(risk_labels, colors):
        group_df = df[df['risk_group'] == risk_group]
        if len(group_df) > 0:
            investments = group_df[invh_cols].values
            mean_inv = investments.mean(axis=0)
            sem_inv = stats.sem(investments, axis=0)
            
            ax3.plot(rounds, mean_inv, 'o-', linewidth=2, markersize=6,
                    label=f'{risk_group} (n={len(group_df)})', color=color, alpha=0.8)
            ax3.fill_between(rounds, mean_inv - sem_inv, mean_inv + sem_inv, 
                           alpha=0.2, color=color)
    
    ax3.set_xlabel('Round', fontsize=12)
    ax3.set_ylabel('Investment', fontsize=12)
    ax3.set_title('Investment Trajectories by Risk', fontsize=14, fontweight='bold')
    ax3.set_xticks(rounds)
    ax3.legend()
    ax3.grid(alpha=0.3)
    
    # 4. Learning by SVO groups
    ax4 = axes[1, 1]
    svo_bins = [-50, 15, 25, 100]
    svo_labels = ['Low SVO', 'Medium SVO', 'High SVO']
    df['svo_group'] = pd.cut(df['degrees'], bins=svo_bins, labels=svo_labels)
    
    colors = ['#9b59b6', '#3498db', '#1abc9c']
    for svo_group, color in zip(svo_labels, colors):
        group_df = df[df['svo_group'] == svo_group]
        if len(group_df) > 0:
            investments = group_df[invh_cols].values
            mean_inv = investments.mean(axis=0)
            sem_inv = stats.sem(investments, axis=0)
            
            ax4.plot(rounds, mean_inv, 'o-', linewidth=2, markersize=6,
                    label=f'{svo_group} (n={len(group_df)})', color=color, alpha=0.8)
            ax4.fill_between(rounds, mean_inv - sem_inv, mean_inv + sem_inv,
                           alpha=0.2, color=color)
    
    ax4.set_xlabel('Round', fontsize=12)
    ax4.set_ylabel('Investment', fontsize=12)
    ax4.set_title('Investment Trajectories by SVO', fontsize=14, fontweight='bold')
    ax4.set_xticks(rounds)
    ax4.legend()
    ax4.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/3_learning_by_demographics.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 3_learning_by_demographics.png")
    plt.close()
    
    # Print group statistics
    print(f"\n{'='*70}")
    print("LEARNING BY DEMOGRAPHICS")
    print(f"{'='*70}")
    
    print("\nBy Age Group:")
    for age_group in age_labels:
        group_df = df[df['age_group'] == age_group]
        if len(group_df) > 0:
            print(f"  {age_group}: n={len(group_df)}, slope={group_df['learning_slope'].mean():.3f}")
    
    print("\nBy Sex:")
    for sex, label in [(0, 'Female'), (1, 'Male')]:
        group_df = df[df['Sex_Male'] == sex]
        print(f"  {label}: n={len(group_df)}, slope={group_df['learning_slope'].mean():.3f}")
    
    print("\nBy Risk Group:")
    for risk_group in risk_labels:
        group_df = df[df['risk_group'] == risk_group]
        if len(group_df) > 0:
            print(f"  {risk_group}: n={len(group_df)}, slope={group_df['learning_slope'].mean():.3f}")
    
    print("\nBy SVO Group:")
    for svo_group in svo_labels:
        group_df = df[df['svo_group'] == svo_group]
        if len(group_df) > 0:
            print(f"  {svo_group}: n={len(group_df)}, slope={group_df['learning_slope'].mean():.3f}")


def main():
    """Run all team dynamics analyses"""
    
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("="*70)
    print("TEAM DYNAMICS AND INDIVIDUAL CORRELATIONS ANALYSIS")
    print("="*70)
    
    # Load data
    df, invh_cols, invp_cols, nd_cols, sh_cols = load_data()
    
    # Run analyses
    print("\n" + "="*70)
    print("ANALYZING TEAM DYNAMICS...")
    print("="*70)
    analyze_team_composition(df)
    
    print("\n" + "="*70)
    print("ANALYZING INDIVIDUAL CORRELATIONS...")
    print("="*70)
    analyze_individual_correlations(df, invh_cols)
    
    print("\n" + "="*70)
    print("ANALYZING LEARNING BY DEMOGRAPHICS...")
    print("="*70)
    analyze_learning_by_demographics(df, invh_cols)
    
    print("\n" + "="*70)
    print("✅ ANALYSIS COMPLETE")
    print("="*70)
    print(f"Figures saved to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
