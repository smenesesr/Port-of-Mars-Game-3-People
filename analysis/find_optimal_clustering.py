#!/usr/bin/env python3
"""
Systematically test different feature combinations for human clustering
Find the most balanced and meaningful clustering
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from itertools import combinations
import json

# Paths
HUMAN_DATA = "../data/human/game1_data_only.csv"
OUTPUT = "../results/clustering_comparison.json"

def load_data():
    """Load and prepare all features"""
    
    df = pd.read_csv(HUMAN_DATA)
    
    # Clean data
    df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
    df['risk taking'] = pd.to_numeric(df['risk taking'], errors='coerce')
    df['degrees'] = pd.to_numeric(df['degrees'], errors='coerce')  # This is SVO!
    
    # Game columns
    invh_cols = [f'G1-InvH{i}' for i in range(1, 9)]  # Own investment
    invp_cols = [f'G1-InvP{i}' for i in range(1, 9)]  # Partners' investment
    nd_cols = [f'G1-ND{i}' for i in range(1, 9)]      # Neighbor difference
    
    # Keep only complete data
    required_cols = ['Age', 'Sex', 'risk taking', 'degrees'] + invh_cols + invp_cols + nd_cols
    df_clean = df.dropna(subset=required_cols).copy()
    
    # Prepare feature groups
    features = {}
    
    # 1. Own investment pattern (8 features)
    features['investment'] = df_clean[invh_cols].values
    
    # 2. Partners' investment (8 features) - what they saw
    features['partners'] = df_clean[invp_cols].values
    
    # 3. Neighbor difference (8 features) - response pattern
    features['neighbor_diff'] = df_clean[nd_cols].values
    
    # 4. Age (1 feature)
    features['age'] = df_clean['Age'].values.reshape(-1, 1)
    
    # 5. Sex (1 feature, encoded)
    features['sex'] = (df_clean['Sex'] == 'Male').astype(int).values.reshape(-1, 1)
    
    # 6. SVO = degrees (1 feature)
    features['svo'] = df_clean['degrees'].values.reshape(-1, 1)
    
    # 7. Risk (1 feature)
    features['risk'] = df_clean['risk taking'].values.reshape(-1, 1)
    
    print(f"📊 Loaded {len(df_clean)} participants")
    print(f"Feature groups:")
    print(f"  - investment: {features['investment'].shape[1]} features (own investment)")
    print(f"  - partners: {features['partners'].shape[1]} features (partners' investment)")
    print(f"  - neighbor_diff: {features['neighbor_diff'].shape[1]} features (response pattern)")
    print(f"  - age: {features['age'].shape[1]} feature")
    print(f"  - sex: {features['sex'].shape[1]} feature")
    print(f"  - svo: {features['svo'].shape[1]} feature (degrees variable)")
    print(f"  - risk: {features['risk'].shape[1]} feature")
    
    return df_clean, features, invh_cols

def evaluate_clustering(X, k_range=[3, 4, 5, 6]):
    """Evaluate clustering for different K values"""
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    results = {}
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = kmeans.fit_predict(X_scaled)
        
        # Metrics
        silhouette = silhouette_score(X_scaled, labels)
        cluster_sizes = [int((labels == i).sum()) for i in range(k)]
        min_size = min(cluster_sizes)
        max_size = max(cluster_sizes)
        size_ratio = min_size / max_size  # Balance metric (closer to 1 = more balanced)
        
        results[k] = {
            'silhouette': float(silhouette),
            'cluster_sizes': cluster_sizes,
            'min_size': int(min_size),
            'max_size': int(max_size),
            'size_ratio': float(size_ratio),
            'min_pct': float(min_size / len(labels) * 100),
        }
    
    return results

def test_feature_combinations(features, min_cluster_pct=5.0):
    """Test all combinations of feature groups"""
    
    feature_groups = ['investment', 'partners', 'neighbor_diff', 'age', 'sex', 'svo', 'risk']
    all_results = []
    
    print("\n" + "="*80)
    print("TESTING FEATURE COMBINATIONS")
    print("="*80)
    
    # Test all combinations (from 1 to 7 features)
    for n_features in range(1, 8):
        for combo in combinations(feature_groups, n_features):
            combo_name = ' + '.join(combo)
            
            # Combine features
            X_list = [features[fg] for fg in combo]
            X = np.hstack(X_list)
            
            # Evaluate clustering
            results = evaluate_clustering(X, k_range=[3, 4, 5, 6])
            
            # Find best K for this combination
            best_k = None
            best_score = -1
            
            for k, metrics in results.items():
                # Only consider if smallest cluster is >= min_cluster_pct
                if metrics['min_pct'] >= min_cluster_pct:
                    # Combined score: silhouette + balance
                    score = metrics['silhouette'] * 0.7 + metrics['size_ratio'] * 0.3
                    if score > best_score:
                        best_score = score
                        best_k = k
            
            if best_k:
                best_metrics = results[best_k]
                all_results.append({
                    'features': combo_name,
                    'n_features': n_features,
                    'best_k': best_k,
                    'silhouette': best_metrics['silhouette'],
                    'size_ratio': best_metrics['size_ratio'],
                    'combined_score': best_score,
                    'cluster_sizes': best_metrics['cluster_sizes'],
                    'min_pct': best_metrics['min_pct'],
                })
                
                print(f"\n{combo_name}")
                print(f"  Best K={best_k}, Silhouette={best_metrics['silhouette']:.3f}, Balance={best_metrics['size_ratio']:.3f}")
                print(f"  Sizes: {best_metrics['cluster_sizes']} (min={best_metrics['min_pct']:.1f}%)")
    
    return all_results

def print_top_results(results, top_n=10):
    """Print top clustering configurations"""
    
    # Sort by combined score
    sorted_results = sorted(results, key=lambda x: x['combined_score'], reverse=True)
    
    print("\n" + "="*80)
    print(f"TOP {top_n} CLUSTERING CONFIGURATIONS")
    print("="*80)
    print(f"{'Rank':<5} {'Features':<40} {'K':<4} {'Sil':<6} {'Bal':<6} {'Score':<7} {'Min%':<6}")
    print("-"*80)
    
    for i, result in enumerate(sorted_results[:top_n], 1):
        print(f"{i:<5} {result['features']:<40} {result['best_k']:<4} "
              f"{result['silhouette']:<6.3f} {result['size_ratio']:<6.3f} "
              f"{result['combined_score']:<7.3f} {result['min_pct']:<6.1f}%")
        print(f"      Cluster sizes: {result['cluster_sizes']}")
    
    return sorted_results

def save_results(results):
    """Save results to JSON"""
    
    with open(OUTPUT, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✅ Saved results to {OUTPUT}")

def main():
    """Main analysis"""
    
    print("="*80)
    print("SYSTEMATIC CLUSTERING FEATURE SELECTION")
    print("="*80)
    
    # Load data
    df, features, inv_cols = load_data()
    
    # Test all combinations
    results = test_feature_combinations(features, min_cluster_pct=5.0)
    
    # Print top results
    top_results = print_top_results(results, top_n=15)
    
    # Save
    save_results(results)
    
    # Recommendation
    print("\n" + "="*80)
    print("RECOMMENDATION")
    print("="*80)
    best = top_results[0]
    print(f"Best configuration: {best['features']}")
    print(f"Number of clusters: {best['best_k']}")
    print(f"Silhouette score: {best['silhouette']:.3f}")
    print(f"Balance ratio: {best['size_ratio']:.3f}")
    print(f"Cluster sizes: {best['cluster_sizes']}")
    print(f"Smallest cluster: {best['min_pct']:.1f}%")

if __name__ == "__main__":
    main()
