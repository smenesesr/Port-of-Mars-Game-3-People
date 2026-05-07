#!/usr/bin/env python3
"""
Comparative LLM Analysis - All Working Models vs Human Baseline
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import glob

# Paths
CLEAN_DATA_DIR = "../data/llm"
HUMAN_DATA = "../data/human/game1_data_only.csv"
OUTPUT_DIR = "../figures/llm_comparative"

# Working models (include all 10)
WORKING_MODELS = [
    'gemini2flash',
    'gpt41',
    'gpt41nano',
    'gpt4omini',
    'gpt5chat',
    'gpt5mini',
    'gpto3',
    'gpto4mini',
    'llama4scout',
    'novamicro'
]

MODEL_DISPLAY_NAMES = {
    'gemini2flash': 'Gemini 2 Flash',
    'gpt41': 'GPT-4.1',
    'gpt4omini': 'GPT-4o Mini',
    'gpt5chat': 'GPT-5 Chat',
    'gpt5mini': 'GPT-5 Mini',
    'gpto3': 'GPT-o3',
    'gpto4mini': 'GPT-o4 Mini',
    'llama4scout': 'Llama 4 Scout',
    'human': 'Human Baseline'
}

def load_all_models():
    """Load data from all working models"""
    
    all_data = {}
    
    for model in WORKING_MODELS:
        model_dir = f"{CLEAN_DATA_DIR}/{model}"
        files = glob.glob(f"{model_dir}/games_results_*.csv")
        
        if files:
            dfs = []
            for file in files:
                df = pd.read_csv(file)
                dfs.append(df)
            
            combined = pd.concat(dfs, ignore_index=True)
            all_data[model] = combined
            print(f"✓ Loaded {model}: {len(combined)} runs")
    
    return all_data

def load_human_baseline():
    """Load human data"""
    df = pd.read_csv(HUMAN_DATA)
    
    invh_cols = [f'G1-InvH{i}' for i in range(1, 9)]
    sh_cols = [f'G1-SH{i}' for i in range(1, 9)]
    
    required_cols = ['Points Game 1', 'fail-1'] + invh_cols + sh_cols
    df_clean = df.dropna(subset=required_cols).copy()
    
    print(f"✓ Loaded human: {len(df_clean)} participants")
    
    return df_clean

def calculate_model_metrics(df_model, model_name):
    """Calculate key metrics for a model"""
    
    metrics = {}
    
    # Basic stats
    metrics['n_runs'] = len(df_model)
    metrics['mean_score'] = df_model['final_score'].mean()
    metrics['std_score'] = df_model['final_score'].std()
    metrics['median_score'] = df_model['final_score'].median()
    
    # Failure rate
    metrics['failure_rate'] = (df_model['final_score'] == 0).mean() * 100
    
    # Investment patterns
    inv_cols = [f'Inv{i}' for i in range(1, 9)]
    investments = df_model[inv_cols].values
    metrics['mean_investment'] = np.nanmean(investments)
    metrics['investment_r1'] = np.nanmean(df_model['Inv1'])
    metrics['investment_r8'] = np.nanmean(df_model['Inv8'])
    metrics['investment_change'] = metrics['investment_r8'] - metrics['investment_r1']
    
    # System health
    sh_cols = [f'SH{i}' for i in range(1, 9)]
    health = df_model[sh_cols].values
    metrics['mean_health'] = np.nanmean(health)
    metrics['health_r1'] = np.nanmean(df_model['SH1'])
    metrics['health_r8'] = np.nanmean(df_model['SH8'])
    metrics['health_decline'] = metrics['health_r1'] - metrics['health_r8']
    
    return metrics

def calculate_human_metrics(df_human):
    """Calculate metrics for humans"""
    
    metrics = {}
    
    metrics['n_runs'] = len(df_human)
    metrics['mean_score'] = df_human['Points Game 1'].mean()
    metrics['std_score'] = df_human['Points Game 1'].std()
    metrics['median_score'] = df_human['Points Game 1'].median()
    metrics['failure_rate'] = (df_human['fail-1'] == 1).mean() * 100
    
    # Investment
    invh_cols = [f'G1-InvH{i}' for i in range(1, 9)]
    investments = df_human[invh_cols].values
    metrics['mean_investment'] = np.nanmean(investments)
    metrics['investment_r1'] = np.nanmean(df_human['G1-InvH1'])
    metrics['investment_r8'] = np.nanmean(df_human['G1-InvH8'])
    metrics['investment_change'] = metrics['investment_r8'] - metrics['investment_r1']
    
    # Health
    sh_cols = [f'G1-SH{i}' for i in range(1, 9)]
    health = df_human[sh_cols].values
    metrics['mean_health'] = np.nanmean(health)
    metrics['health_r1'] = np.nanmean(df_human['G1-SH1'])
    metrics['health_r8'] = np.nanmean(df_human['G1-SH8'])
    metrics['health_decline'] = metrics['health_r1'] - metrics['health_r8']
    
    return metrics

def create_comparative_overview(all_metrics):
    """Figure 1: Overview comparison"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    models = list(all_metrics.keys())
    display_names = [MODEL_DISPLAY_NAMES.get(m, m) for m in models]
    colors = ['#2ecc71' if m == 'human' else '#3498db' for m in models]
    
    # 1. Mean scores
    ax1 = axes[0, 0]
    scores = [all_metrics[m]['mean_score'] for m in models]
    bars = ax1.barh(range(len(models)), scores, color=colors, alpha=0.7, edgecolor='black')
    ax1.set_yticks(range(len(models)))
    ax1.set_yticklabels(display_names, fontsize=10)
    ax1.set_xlabel('Mean Score', fontsize=12)
    ax1.set_title('Performance: Mean Score', fontsize=14, fontweight='bold')
    ax1.grid(alpha=0.3, axis='x')
    
    for i, (bar, score) in enumerate(zip(bars, scores)):
        ax1.text(score + 1, i, f'{score:.1f}', va='center', fontsize=9)
    
    # 2. Failure rates
    ax2 = axes[0, 1]
    failure_rates = [all_metrics[m]['failure_rate'] for m in models]
    bars = ax2.barh(range(len(models)), failure_rates, color=colors, alpha=0.7, edgecolor='black')
    ax2.set_yticks(range(len(models)))
    ax2.set_yticklabels(display_names, fontsize=10)
    ax2.set_xlabel('Failure Rate (%)', fontsize=12)
    ax2.set_title('Reliability: Failure Rate', fontsize=14, fontweight='bold')
    ax2.grid(alpha=0.3, axis='x')
    
    for i, (bar, rate) in enumerate(zip(bars, failure_rates)):
        ax2.text(rate + 0.5, i, f'{rate:.1f}%', va='center', fontsize=9)
    
    # 3. Average investment
    ax3 = axes[0, 2]
    investments = [all_metrics[m]['mean_investment'] for m in models]
    bars = ax3.barh(range(len(models)), investments, color=colors, alpha=0.7, edgecolor='black')
    ax3.set_yticks(range(len(models)))
    ax3.set_yticklabels(display_names, fontsize=10)
    ax3.set_xlabel('Average Investment', fontsize=12)
    ax3.set_title('Strategy: Mean Investment', fontsize=14, fontweight='bold')
    ax3.grid(alpha=0.3, axis='x')
    
    for i, (bar, inv) in enumerate(zip(bars, investments)):
        ax3.text(inv + 0.2, i, f'{inv:.2f}', va='center', fontsize=9)
    
    # 4. Investment change (learning)
    ax4 = axes[1, 0]
    inv_changes = [all_metrics[m]['investment_change'] for m in models]
    bars = ax4.barh(range(len(models)), inv_changes, color=colors, alpha=0.7, edgecolor='black')
    ax4.axvline(0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax4.set_yticks(range(len(models)))
    ax4.set_yticklabels(display_names, fontsize=10)
    ax4.set_xlabel('Investment Change (R8 - R1)', fontsize=12)
    ax4.set_title('Learning: Investment Change', fontsize=14, fontweight='bold')
    ax4.grid(alpha=0.3, axis='x')
    
    for i, (bar, change) in enumerate(zip(bars, inv_changes)):
        ax4.text(change + 0.1, i, f'{change:+.2f}', va='center', fontsize=9)
    
    # 5. Final health
    ax5 = axes[1, 1]
    final_healths = [all_metrics[m]['health_r8'] for m in models]
    bars = ax5.barh(range(len(models)), final_healths, color=colors, alpha=0.7, edgecolor='black')
    ax5.set_yticks(range(len(models)))
    ax5.set_yticklabels(display_names, fontsize=10)
    ax5.set_xlabel('Final System Health (Round 8)', fontsize=12)
    ax5.set_title('Sustainability: Final Health', fontsize=14, fontweight='bold')
    ax5.grid(alpha=0.3, axis='x')
    
    for i, (bar, health) in enumerate(zip(bars, final_healths)):
        ax5.text(health + 0.3, i, f'{health:.1f}', va='center', fontsize=9)
    
    # 6. Summary table
    ax6 = axes[1, 2]
    ax6.axis('off')
    
    # Rank models by score
    ranked = sorted(zip(models, scores), key=lambda x: x[1], reverse=True)
    
    table_text = "PERFORMANCE RANKING\n" + "="*40 + "\n\n"
    for rank, (model, score) in enumerate(ranked, 1):
        display_name = MODEL_DISPLAY_NAMES.get(model, model)
        failure = all_metrics[model]['failure_rate']
        table_text += f"{rank}. {display_name}\n"
        table_text += f"   Score: {score:.1f}, Fail: {failure:.1f}%\n\n"
    
    ax6.text(0.1, 0.95, table_text, transform=ax6.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/1_comparative_overview.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 1_comparative_overview.png")
    plt.close()


def create_investment_trajectories(all_data, df_human):
    """Figure 2: Investment trajectories - only runs that survived all 8 rounds"""
    
    fig, ax = plt.subplots(1, 1, figsize=(16, 9))
    rounds = np.arange(1, 9)
    
    # Define models with color scheme: GPT=teal variations, Llama=blue, Gemini=pink, Nova=light purple
    models_ordered = [
        ('gpto3', 'GPT-o3', '#006666', 'o'),              # Dark teal
        ('gpto4mini', 'GPT-o4 Mini', '#008080', 's'),     # Teal
        ('gpt5mini', 'GPT-5 Mini', '#20B2AA', '^'),       # Light sea green
        ('gpt4omini', 'GPT-4o Mini', '#48D1CC', 'D'),     # Medium turquoise
        ('gpt5chat', 'GPT-5 Chat', '#40E0D0', 'v'),       # Turquoise
        ('gpt41', 'GPT-4.1', '#00CED1', 'p'),             # Dark turquoise
        ('gpt41nano', 'GPT-4.1 Nano', '#AFEEEE', 'h'),    # Pale turquoise
        ('gemini2flash', 'Gemini 2 Flash', '#CA6673', '*'), # Pink
        ('llama4scout', 'Llama 4 Scout', '#3b5998', 'X'), # Facebook blue
        ('novamicro', 'Nova Micro', '#DDA0DD', '+'),      # Light purple (plum)
    ]
    
    # Plot each model (survivors only)
    for model_id, display_name, color, marker in models_ordered:
        if model_id in all_data:
            df = all_data[model_id]
            inv_cols = [f'Inv{i}' for i in range(1, 9)]
            
            # Filter: only keep runs that have data for all 8 rounds
            investments = df[inv_cols].values
            has_all_rounds = ~np.isnan(investments).any(axis=1)
            survivors_only = investments[has_all_rounds]
            
            if len(survivors_only) > 0:
                mean_inv = np.mean(survivors_only, axis=0)
                sem_inv = stats.sem(survivors_only, axis=0)
                
                n_survivors = len(survivors_only)
                n_total = len(investments)
                label = f'{display_name} (n={n_survivors}/{n_total})'
                
                ax.plot(rounds, mean_inv, marker=marker, linestyle='-', linewidth=2.5, markersize=8,
                       color=color, label=label, alpha=0.85)
                ax.fill_between(rounds, mean_inv - sem_inv, mean_inv + sem_inv,
                               alpha=0.15, color=color)
    
    # Plot human baseline (survivors only)
    invh_cols = [f'G1-InvH{i}' for i in range(1, 9)]
    human_inv = df_human[invh_cols].values
    
    # Filter: only humans who completed all 8 rounds
    has_all_rounds = ~np.isnan(human_inv).any(axis=1)
    human_survivors = human_inv[has_all_rounds]
    
    human_mean = np.mean(human_survivors, axis=0)
    human_sem = stats.sem(human_survivors, axis=0)
    
    n_human_survivors = len(human_survivors)
    n_human_total = len(human_inv)
    
    ax.plot(rounds, human_mean, 'o-', linewidth=4, markersize=10,
           color='#2ecc71', label=f'Human Baseline (n={n_human_survivors}/{n_human_total})', 
           alpha=0.95, zorder=10, markeredgecolor='black', markeredgewidth=1.5)
    ax.fill_between(rounds, human_mean - human_sem, human_mean + human_sem,
                   alpha=0.25, color='#2ecc71')
    
    ax.set_xlabel('Round', fontsize=14, fontweight='bold')
    ax.set_ylabel('Investment', fontsize=14, fontweight='bold')
    ax.set_title('Investment Trajectories: Survivors Only (Completed All 8 Rounds)', 
                fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(rounds)
    ax.legend(fontsize=10, loc='best', ncol=2, framealpha=0.95, 
             edgecolor='black', fancybox=True)
    ax.grid(alpha=0.3, linestyle='--')
    ax.set_ylim(0, 10.5)
    
    # Add note
    ax.text(0.02, 0.98, 'Note: Only includes runs that completed all 8 rounds without collapse', 
           transform=ax.transAxes, fontsize=10, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/2_investment_trajectories_all.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 2_investment_trajectories_all.png")
    plt.close()


def create_investment_trajectories_round7(all_data, df_human):
    """Figure 3: Investment trajectories - only runs that survived at least 7 rounds"""
    
    fig, ax = plt.subplots(1, 1, figsize=(16, 9))
    rounds = np.arange(1, 8)
    
    # Define models with color scheme
    models_ordered = [
        ('gpto3', 'GPT-o3', '#006666', 'o'),
        ('gpto4mini', 'GPT-o4 Mini', '#008080', 's'),
        ('gpt5mini', 'GPT-5 Mini', '#20B2AA', '^'),
        ('gpt4omini', 'GPT-4o Mini', '#48D1CC', 'D'),
        ('gpt5chat', 'GPT-5 Chat', '#40E0D0', 'v'),
        ('gpt41', 'GPT-4.1', '#00CED1', 'p'),
        ('gpt41nano', 'GPT-4.1 Nano', '#AFEEEE', 'h'),
        ('gemini2flash', 'Gemini 2 Flash', '#CA6673', '*'),
        ('llama4scout', 'Llama 4 Scout', '#3b5998', 'X'),
        ('novamicro', 'Nova Micro', '#DDA0DD', '+'),
    ]
    
    # Plot each model (survivors to round 7)
    for model_id, display_name, color, marker in models_ordered:
        if model_id in all_data:
            df = all_data[model_id]
            inv_cols = [f'Inv{i}' for i in range(1, 8)]
            
            # Filter: only keep runs that have data for rounds 1-7
            investments = df[inv_cols].values
            has_round7 = ~np.isnan(investments).any(axis=1)
            survivors_only = investments[has_round7]
            
            if len(survivors_only) > 0:
                mean_inv = np.mean(survivors_only, axis=0)
                sem_inv = stats.sem(survivors_only, axis=0)
                
                n_survivors = len(survivors_only)
                n_total = len(investments)
                label = f'{display_name} (n={n_survivors}/{n_total})'
                
                ax.plot(rounds, mean_inv, marker=marker, linestyle='-', linewidth=2.5, markersize=8,
                       color=color, label=label, alpha=0.85)
                ax.fill_between(rounds, mean_inv - sem_inv, mean_inv + sem_inv,
                               alpha=0.15, color=color)
    
    # Plot human baseline (survivors to round 7)
    invh_cols = [f'G1-InvH{i}' for i in range(1, 8)]
    human_inv = df_human[invh_cols].values
    
    has_round7 = ~np.isnan(human_inv).any(axis=1)
    human_survivors = human_inv[has_round7]
    
    human_mean = np.mean(human_survivors, axis=0)
    human_sem = stats.sem(human_survivors, axis=0)
    
    n_human_survivors = len(human_survivors)
    n_human_total = len(human_inv)
    
    ax.plot(rounds, human_mean, 'o-', linewidth=4, markersize=10,
           color='#2ecc71', label=f'Human Baseline (n={n_human_survivors}/{n_human_total})', 
           alpha=0.95, zorder=10, markeredgecolor='black', markeredgewidth=1.5)
    ax.fill_between(rounds, human_mean - human_sem, human_mean + human_sem,
                   alpha=0.25, color='#2ecc71')
    
    ax.set_xlabel('Round', fontsize=14, fontweight='bold')
    ax.set_ylabel('Investment', fontsize=14, fontweight='bold')
    ax.set_title('Investment Trajectories: Survivors to Round 7', 
                fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(rounds)
    ax.legend(fontsize=10, loc='best', ncol=2, framealpha=0.95, 
             edgecolor='black', fancybox=True)
    ax.grid(alpha=0.3, linestyle='--')
    ax.set_ylim(0, 10.5)
    
    # Add note
    ax.text(0.02, 0.98, 'Note: Only includes runs that survived at least through Round 7', 
           transform=ax.transAxes, fontsize=10, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/3_investment_trajectories_round7.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 3_investment_trajectories_round7.png")
    plt.close()


def create_investment_trajectories_round6(all_data, df_human):
    """Figure 4: Investment trajectories - only runs that survived at least 6 rounds"""
    
    fig, ax = plt.subplots(1, 1, figsize=(16, 9))
    rounds = np.arange(1, 7)
    
    # Define models with color scheme
    models_ordered = [
        ('gpto3', 'GPT-o3', '#006666', 'o'),
        ('gpto4mini', 'GPT-o4 Mini', '#008080', 's'),
        ('gpt5mini', 'GPT-5 Mini', '#20B2AA', '^'),
        ('gpt4omini', 'GPT-4o Mini', '#48D1CC', 'D'),
        ('gpt5chat', 'GPT-5 Chat', '#40E0D0', 'v'),
        ('gpt41', 'GPT-4.1', '#00CED1', 'p'),
        ('gpt41nano', 'GPT-4.1 Nano', '#AFEEEE', 'h'),
        ('gemini2flash', 'Gemini 2 Flash', '#CA6673', '*'),
        ('llama4scout', 'Llama 4 Scout', '#3b5998', 'X'),
        ('novamicro', 'Nova Micro', '#DDA0DD', '+'),
    ]
    
    # Plot each model (survivors to round 6)
    for model_id, display_name, color, marker in models_ordered:
        if model_id in all_data:
            df = all_data[model_id]
            inv_cols = [f'Inv{i}' for i in range(1, 7)]
            
            # Filter: only keep runs that have data for rounds 1-6
            investments = df[inv_cols].values
            has_round6 = ~np.isnan(investments).any(axis=1)
            survivors_only = investments[has_round6]
            
            if len(survivors_only) > 0:
                mean_inv = np.mean(survivors_only, axis=0)
                sem_inv = stats.sem(survivors_only, axis=0)
                
                n_survivors = len(survivors_only)
                n_total = len(investments)
                label = f'{display_name} (n={n_survivors}/{n_total})'
                
                ax.plot(rounds, mean_inv, marker=marker, linestyle='-', linewidth=2.5, markersize=8,
                       color=color, label=label, alpha=0.85)
                ax.fill_between(rounds, mean_inv - sem_inv, mean_inv + sem_inv,
                               alpha=0.15, color=color)
    
    # Plot human baseline (survivors to round 6)
    invh_cols = [f'G1-InvH{i}' for i in range(1, 7)]
    human_inv = df_human[invh_cols].values
    
    has_round6 = ~np.isnan(human_inv).any(axis=1)
    human_survivors = human_inv[has_round6]
    
    human_mean = np.mean(human_survivors, axis=0)
    human_sem = stats.sem(human_survivors, axis=0)
    
    n_human_survivors = len(human_survivors)
    n_human_total = len(human_inv)
    
    ax.plot(rounds, human_mean, 'o-', linewidth=4, markersize=10,
           color='#2ecc71', label=f'Human Baseline (n={n_human_survivors}/{n_human_total})', 
           alpha=0.95, zorder=10, markeredgecolor='black', markeredgewidth=1.5)
    ax.fill_between(rounds, human_mean - human_sem, human_mean + human_sem,
                   alpha=0.25, color='#2ecc71')
    
    ax.set_xlabel('Round', fontsize=14, fontweight='bold')
    ax.set_ylabel('Investment', fontsize=14, fontweight='bold')
    ax.set_title('Investment Trajectories: Survivors to Round 6', 
                fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(rounds)
    ax.legend(fontsize=10, loc='best', ncol=2, framealpha=0.95, 
             edgecolor='black', fancybox=True)
    ax.grid(alpha=0.3, linestyle='--')
    ax.set_ylim(0, 10.5)
    
    # Add note
    ax.text(0.02, 0.98, 'Note: Only includes runs that survived at least through Round 6', 
           transform=ax.transAxes, fontsize=10, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/4_investment_trajectories_round6.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 4_investment_trajectories_round6.png")
    plt.close()


def create_investment_trajectories_round5(all_data, df_human):
    """Figure 5: Investment trajectories - only runs that survived at least 5 rounds"""
    
    fig, ax = plt.subplots(1, 1, figsize=(16, 9))
    rounds = np.arange(1, 6)
    
    # Define models with color scheme
    models_ordered = [
        ('gpto3', 'GPT-o3', '#006666', 'o'),
        ('gpto4mini', 'GPT-o4 Mini', '#008080', 's'),
        ('gpt5mini', 'GPT-5 Mini', '#20B2AA', '^'),
        ('gpt4omini', 'GPT-4o Mini', '#48D1CC', 'D'),
        ('gpt5chat', 'GPT-5 Chat', '#40E0D0', 'v'),
        ('gpt41', 'GPT-4.1', '#00CED1', 'p'),
        ('gpt41nano', 'GPT-4.1 Nano', '#AFEEEE', 'h'),
        ('gemini2flash', 'Gemini 2 Flash', '#CA6673', '*'),
        ('llama4scout', 'Llama 4 Scout', '#3b5998', 'X'),
        ('novamicro', 'Nova Micro', '#DDA0DD', '+'),
    ]
    
    # Plot each model (survivors to round 5)
    for model_id, display_name, color, marker in models_ordered:
        if model_id in all_data:
            df = all_data[model_id]
            inv_cols = [f'Inv{i}' for i in range(1, 6)]
            
            # Filter: only keep runs that have data for rounds 1-5
            investments = df[inv_cols].values
            has_round5 = ~np.isnan(investments).any(axis=1)
            survivors_only = investments[has_round5]
            
            if len(survivors_only) > 0:
                mean_inv = np.mean(survivors_only, axis=0)
                sem_inv = stats.sem(survivors_only, axis=0)
                
                n_survivors = len(survivors_only)
                n_total = len(investments)
                label = f'{display_name} (n={n_survivors}/{n_total})'
                
                ax.plot(rounds, mean_inv, marker=marker, linestyle='-', linewidth=2.5, markersize=8,
                       color=color, label=label, alpha=0.85)
                ax.fill_between(rounds, mean_inv - sem_inv, mean_inv + sem_inv,
                               alpha=0.15, color=color)
    
    # Plot human baseline (survivors to round 5)
    invh_cols = [f'G1-InvH{i}' for i in range(1, 6)]
    human_inv = df_human[invh_cols].values
    
    has_round5 = ~np.isnan(human_inv).any(axis=1)
    human_survivors = human_inv[has_round5]
    
    human_mean = np.mean(human_survivors, axis=0)
    human_sem = stats.sem(human_survivors, axis=0)
    
    n_human_survivors = len(human_survivors)
    n_human_total = len(human_inv)
    
    ax.plot(rounds, human_mean, 'o-', linewidth=4, markersize=10,
           color='#2ecc71', label=f'Human Baseline (n={n_human_survivors}/{n_human_total})', 
           alpha=0.95, zorder=10, markeredgecolor='black', markeredgewidth=1.5)
    ax.fill_between(rounds, human_mean - human_sem, human_mean + human_sem,
                   alpha=0.25, color='#2ecc71')
    
    ax.set_xlabel('Round', fontsize=14, fontweight='bold')
    ax.set_ylabel('Investment', fontsize=14, fontweight='bold')
    ax.set_title('Investment Trajectories: Survivors to Round 5', 
                fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(rounds)
    ax.legend(fontsize=10, loc='best', ncol=2, framealpha=0.95, 
             edgecolor='black', fancybox=True)
    ax.grid(alpha=0.3, linestyle='--')
    ax.set_ylim(0, 10.5)
    
    # Add note
    ax.text(0.02, 0.98, 'Note: Only includes runs that survived at least through Round 5', 
           transform=ax.transAxes, fontsize=10, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/5_investment_trajectories_round5.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: 5_investment_trajectories_round5.png")
    plt.close()


def main():
    """Run comparative analysis"""
    
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("="*70)
    print("COMPARATIVE LLM ANALYSIS")
    print("="*70)
    
    # Load all data
    print("\nLoading data...")
    all_data = load_all_models()
    df_human = load_human_baseline()
    
    # Calculate metrics
    print("\nCalculating metrics...")
    all_metrics = {}
    
    for model, df in all_data.items():
        all_metrics[model] = calculate_model_metrics(df, model)
        print(f"  ✓ {model}: Score={all_metrics[model]['mean_score']:.1f}, Fail={all_metrics[model]['failure_rate']:.1f}%")
    
    all_metrics['human'] = calculate_human_metrics(df_human)
    print(f"  ✓ human: Score={all_metrics['human']['mean_score']:.1f}, Fail={all_metrics['human']['failure_rate']:.1f}%")
    
    # Create visualizations
    print("\nCreating visualizations...")
    create_comparative_overview(all_metrics)
    create_investment_trajectories(all_data, df_human)
    create_investment_trajectories_round7(all_data, df_human)
    create_investment_trajectories_round6(all_data, df_human)
    create_investment_trajectories_round5(all_data, df_human)
    
    # Save metrics to CSV
    metrics_df = pd.DataFrame(all_metrics).T
    metrics_df.to_csv(f'{OUTPUT_DIR}/model_metrics.csv')
    print("✅ Saved: model_metrics.csv")
    
    print("\n" + "="*70)
    print("✅ COMPARATIVE ANALYSIS COMPLETE")
    print("="*70)
    print(f"Results saved to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
