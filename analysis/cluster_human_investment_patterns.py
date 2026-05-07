#!/usr/bin/env python3
"""
Human clustering based on investment patterns across 8 rounds
Uses the investment trajectory (round-by-round) as the primary feature
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import json

# Paths
HUMAN_DATA = "../data/human/game1_data_only.csv"
OUTPUT_DIR = "../results"

def load_and_prepare_data():
    """Load human data and prepare features for clustering"""
    
    df = pd.read_csv(HUMAN_DATA)
    
    # Clean data
    df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
    df['risk taking'] = pd.to_numeric(df['risk taking'], errors='coerce')
    df['degrees'] = pd.to_numeric(df['degrees'], errors='coerce')  # SVO
    
    # Game columns (8 rounds)
    invh_cols = [f'G1-InvH{i}' for i in range(1, 9)]  # Own investment
    invp_cols = [f'G1-InvP{i}' for i in range(1, 9)]  # Partners' investment
    nd_cols = [f'G1-ND{i}' for i in range(1, 9)]      # Neighbor difference
    
    # Keep only rows with complete data
    required_cols = ['Age', 'Sex', 'risk taking', 'degrees'] + invh_cols + invp_cols + nd_cols
    df_clean = df.dropna(subset=required_cols).copy()
    
    # Prepare features for CLUSTERING (investment + demographics + social preferences)
    features = []
    feature_names = []
    
    # 1. Own investment pattern (8 rounds)
    investments = df_clean[invh_cols].values
    features.append(investments)
    feature_names.extend(invh_cols)
    
    # 2. Demographics (2 features)
    age = df_clean['Age'].values.reshape(-1, 1)
    features.append(age)
    feature_names.append('Age')
    
    sex_encoded = (df_clean['Sex'] == 'Male').astype(int).values.reshape(-1, 1)
    features.append(sex_encoded)
    feature_names.append('Sex_Male')
    
    # 3. Social preferences (2 features)
    svo = df_clean['degrees'].values.reshape(-1, 1)
    features.append(svo)
    feature_names.append('SVO_degrees')
    
    risk = df_clean['risk taking'].values.reshape(-1, 1)
    features.append(risk)
    feature_names.append('Risk_taking')
    
    # Combine features for clustering
    X = np.hstack(features)
    
    print(f"📊 Loaded {len(df_clean)} participants with complete data")
    print(f"📊 Clustering features: {len(feature_names)} total (12 features)")
    print(f"   - Investment: 8 rounds")
    print(f"   - Demographics: Age, Sex")
    print(f"   - Social preferences: SVO (degrees), Risk")
    print(f"📊 Interaction data (for analysis): Partners' investment, Neighbor difference")
    print(f"   - Social preferences: Prosocial, Individualistic, Competitive")
    print(f"   - Risk taking: 1 variable")
    
    return df_clean, X, invh_cols, invp_cols, nd_cols, feature_names

def find_optimal_clusters(X, max_k=10):
    """Find optimal number of clusters using silhouette score"""
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    silhouette_scores = []
    K_range = range(2, max_k + 1)
    
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = kmeans.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)
        silhouette_scores.append(score)
        print(f"K={k}: silhouette={score:.3f}")
    
    # Plot
    plt.figure(figsize=(8, 5))
    plt.plot(K_range, silhouette_scores, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('Number of Clusters (K)', fontsize=12, fontweight='bold')
    plt.ylabel('Silhouette Score', fontsize=12, fontweight='bold')
    plt.title('Optimal Number of Clusters', fontsize=13, fontweight='bold')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/silhouette_scores.png", dpi=300, bbox_inches='tight')
    print(f"✅ Saved silhouette plot")
    
    optimal_k = K_range[np.argmax(silhouette_scores)]
    print(f"\n🎯 Optimal K = {optimal_k} (silhouette = {max(silhouette_scores):.3f})")
    
    return optimal_k

def perform_clustering(df, X, n_clusters):
    """Perform K-means clustering on all features"""
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
    cluster_labels = kmeans.fit_predict(X_scaled)
    
    df['cluster'] = cluster_labels
    
    print(f"\n📊 Cluster sizes:")
    for i in range(n_clusters):
        count = (cluster_labels == i).sum()
        pct = count / len(cluster_labels) * 100
        print(f"  Cluster {i}: {count} ({pct:.1f}%)")
    
    return df, cluster_labels, kmeans

def analyze_clusters(df, inv_cols, invp_cols, nd_cols, n_clusters):
    """Analyze characteristics of each cluster including interaction patterns"""
    
    results = {}
    
    for cluster_id in range(n_clusters):
        cluster_mask = df['cluster'] == cluster_id
        cluster_df = df[cluster_mask]
        
        # Investment pattern
        cluster_inv = cluster_df[inv_cols]
        inv_mean = cluster_inv.mean(axis=0).values
        inv_std = cluster_inv.std(axis=0).values
        
        # Partners' investment pattern
        cluster_partners = cluster_df[invp_cols]
        partners_mean = cluster_partners.mean(axis=0).values
        
        # Neighbor difference pattern (response)
        cluster_nd = cluster_df[nd_cols]
        nd_mean = cluster_nd.mean(axis=0).values
        
        # Learning trend
        rounds = np.arange(1, 9)
        trends = []
        for idx in cluster_inv.index:
            inv_trajectory = cluster_inv.loc[idx].values
            if inv_trajectory.sum() > 0:
                slope = np.polyfit(rounds, inv_trajectory, 1)[0]
                trends.append(slope)
        
        # Performance
        mean_score = cluster_df['Points Game 1'].mean()
        failure_rate = (cluster_df['fail-1'] == 1).mean() * 100
        
        # Demographics
        mean_age = cluster_df['Age'].mean()
        gender_dist = cluster_df['Sex'].value_counts().to_dict()
        
        # Social preferences
        mean_svo = cluster_df['degrees'].mean()
        
        # Risk taking
        mean_risk = cluster_df['risk taking'].mean()
        
        results[f'cluster_{cluster_id}'] = {
            'size': int(cluster_mask.sum()),
            'percentage': float((cluster_mask.sum() / len(df)) * 100),
            'investment_pattern': {
                'mean_by_round': [float(x) for x in inv_mean.tolist()],
                'std_by_round': [float(x) for x in inv_std.tolist()],
                'total_mean': float(inv_mean.sum()),
                'learning_trend_mean': float(np.mean(trends) if trends else 0),
                'learning_trend_std': float(np.std(trends) if trends else 0),
            },
            'interaction_patterns': {
                'partners_investment': [float(x) for x in partners_mean.tolist()],
                'neighbor_difference': [float(x) for x in nd_mean.tolist()],
                'avg_partner_investment': float(partners_mean.mean()),
                'avg_neighbor_diff': float(nd_mean.mean()),
            },
            'performance': {
                'mean_score': float(mean_score),
                'failure_rate': float(failure_rate),
            },
            'demographics': {
                'mean_age': float(mean_age),
                'gender_distribution': {k: int(v) for k, v in gender_dist.items()},
            },
            'social_preferences': {
                'svo_degrees': float(mean_svo),
            },
            'risk_taking': float(mean_risk),
        }
        
        print(f"\n{'='*60}")
        print(f"CLUSTER {cluster_id} (n={cluster_mask.sum()}, {results[f'cluster_{cluster_id}']['percentage']:.1f}%)")
        print(f"{'='*60}")
        print(f"Investment: {inv_mean.round(1)}")
        print(f"Partners' investment: {partners_mean.round(1)}")
        print(f"Neighbor difference: {nd_mean.round(1)}")
        print(f"Learning trend: {results[f'cluster_{cluster_id}']['investment_pattern']['learning_trend_mean']:+.3f}")
        print(f"Score: {mean_score:.1f}, Failure: {failure_rate:.1f}%")
        print(f"Age: {mean_age:.1f}, Risk: {mean_risk:.2f}")
        print(f"SVO (degrees): {mean_svo:.2f}")
    
    return results

def visualize_clusters(df, investments, inv_cols, n_clusters):
    """Create visualizations of investment clusters"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    rounds = np.arange(1, 9)
    colors = plt.cm.Set2(np.linspace(0, 1, n_clusters))
    
    # 1. Investment trajectories by cluster
    ax1 = axes[0, 0]
    for cluster_id in range(n_clusters):
        cluster_mask = df['cluster'] == cluster_id
        cluster_inv = investments[cluster_mask]
        
        mean_inv = cluster_inv.mean(axis=0)
        std_inv = cluster_inv.std(axis=0)
        
        ax1.plot(rounds, mean_inv, 'o-', color=colors[cluster_id], 
                linewidth=2, markersize=8, label=f'Cluster {cluster_id} (n={cluster_mask.sum()})')
        ax1.fill_between(rounds, mean_inv - std_inv, mean_inv + std_inv, 
                         color=colors[cluster_id], alpha=0.2)
    
    ax1.set_xlabel('Round', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Investment', fontsize=11, fontweight='bold')
    ax1.set_title('Investment Trajectories by Cluster', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)
    
    # 2. Score distribution by cluster
    ax2 = axes[0, 1]
    cluster_scores = [df[df['cluster'] == i]['Points Game 1'].values 
                     for i in range(n_clusters)]
    bp = ax2.boxplot(cluster_scores, labels=[f'C{i}' for i in range(n_clusters)],
                     patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    ax2.set_xlabel('Cluster', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Score', fontsize=11, fontweight='bold')
    ax2.set_title('Score Distribution by Cluster', fontsize=12, fontweight='bold')
    ax2.grid(alpha=0.3, axis='y')
    
    # 3. Failure rate by cluster
    ax3 = axes[1, 0]
    failure_rates = [((df[df['cluster'] == i]['fail-1'] == 1).mean() * 100) 
                    for i in range(n_clusters)]
    bars = ax3.bar(range(n_clusters), failure_rates, color=colors, alpha=0.8)
    ax3.set_xlabel('Cluster', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Failure Rate (%)', fontsize=11, fontweight='bold')
    ax3.set_title('Failure Rate by Cluster', fontsize=12, fontweight='bold')
    ax3.set_xticks(range(n_clusters))
    ax3.set_xticklabels([f'C{i}' for i in range(n_clusters)])
    ax3.grid(alpha=0.3, axis='y')
    
    # 4. Cluster sizes
    ax4 = axes[1, 1]
    sizes = [(df['cluster'] == i).sum() for i in range(n_clusters)]
    ax4.pie(sizes, labels=[f'Cluster {i}\n({s})' for i, s in enumerate(sizes)],
           colors=colors, autopct='%1.1f%%', startangle=90)
    ax4.set_title('Cluster Sizes', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/cluster_analysis.png", dpi=300, bbox_inches='tight')
    print(f"\n✅ Saved cluster visualization")

def save_results(df, results, n_clusters):
    """Save clustering results"""
    
    # Save cluster assignments
    df[['Game 1 id', 'cluster', 'Points Game 1', 'fail-1', 'Age', 'Sex']].to_csv(
        f"{OUTPUT_DIR}/cluster_assignments.csv", index=False)
    
    # Save analysis results
    with open(f"{OUTPUT_DIR}/cluster_analysis.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✅ Saved results to {OUTPUT_DIR}/")

def main():
    """Main analysis pipeline"""
    
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("="*70)
    print("HUMAN INVESTMENT PATTERN CLUSTERING")
    print("="*70)
    
    # Load data
    df, X, inv_cols, invp_cols, nd_cols, feature_names = load_and_prepare_data()
    
    # Find optimal clusters
    print("\n" + "="*70)
    print("FINDING OPTIMAL NUMBER OF CLUSTERS")
    print("="*70)
    optimal_k = find_optimal_clusters(X, max_k=8)
    
    # Use K=4 (second best)
    print("\n" + "="*70)
    print(f"USING K=4 (second best silhouette score)")
    print("="*70)
    optimal_k = 4
    
    # Perform clustering
    print("\n" + "="*70)
    print(f"CLUSTERING WITH K={optimal_k}")
    print("="*70)
    df, labels, kmeans = perform_clustering(df, X, optimal_k)
    
    # Analyze clusters
    print("\n" + "="*70)
    print("CLUSTER ANALYSIS")
    print("="*70)
    results = analyze_clusters(df, inv_cols, invp_cols, nd_cols, optimal_k)
    
    # Visualize
    print("\n" + "="*70)
    print("CREATING VISUALIZATIONS")
    print("="*70)
    investments = df[inv_cols]
    visualize_clusters(df, investments, inv_cols, optimal_k)
    
    # Save
    save_results(df, results, optimal_k)
    
    print("\n" + "="*70)
    print("✅ ANALYSIS COMPLETE")
    print("="*70)

if __name__ == "__main__":
    main()
