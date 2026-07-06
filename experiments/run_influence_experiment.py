import os
import time
import pandas as pd
import numpy as np
import networkx as nx
from src.influence.graph_loader import load_snap_graph, extract_subgraph
from src.influence.k_ic_model import InfluenceFunction
from src.influence.noisy_influence import NoisyInfluenceFunction
from src.core.greedy_algorithms import k_greedy_ts
from src.baselines.baselines import random_baseline_ts, degree_baseline_ts
from src.config import RESULTS_DIR, EPINIONS_PATH

def run_experiment(
    graph_path=EPINIONS_PATH,
    noise_type="AG",
    vary_param="k",
    max_nodes=1000,
    num_simulations=50,
    n_runs=10,
    fixed_k=8,
    fixed_B=75,
    fixed_eps=0.3,
    verbose=True
):
    print(f"=== Starting Influence Maximization Experiment (Varying {vary_param}, Noise: {noise_type}) ===")
    print(f"Loading graph from {graph_path}...")
    G = load_snap_graph(graph_path)
    print(f"Graph loaded with {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
    
    print(f"Extracting subgraph with max {max_nodes} nodes...")
    # Seed 42 for subgraph extraction ensures consistency across comparisons
    subgraph = extract_subgraph(G, max_nodes, seed=42)
    V = set(subgraph.nodes())
    print(f"Subgraph extracted: {len(V)} nodes, {subgraph.number_of_edges()} edges.")
    
    # Define parameters to test based on variation type
    if vary_param == "k":
        params_to_test = [2, 4, 6, 8, 10]
    elif vary_param == "B":
        params_to_test = [5, 20, 40, 60, 80, 100]
    elif vary_param == "epsilon":
        params_to_test = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
    else:
        raise ValueError(f"Unknown variation parameter: {vary_param}")
        
    results = []
    
    for val in params_to_test:
        # Determine specific parameter set
        k = val if vary_param == "k" else fixed_k
        B = val if vary_param == "B" else fixed_B
        eps = val if vary_param == "epsilon" else fixed_eps
        
        # Clip B to graph size to avoid infinite loops or empty options
        B = min(B, len(V))
        
        print(f"\n--- Testing: k={k}, B={B}, epsilon={eps:.1f} ---")
        
        run_vals_gr_I = []
        run_vals_gr_F = []
        run_vals_random = []
        run_vals_degree = []
        
        for run in range(n_runs):
            run_seed = 100 + run * 57
            
            # 1. Base Influence Function (f)
            I = InfluenceFunction(subgraph, k, num_simulations=num_simulations, seed=run_seed)
            
            # 2. To build Adversarial Noise (AG), we need the greedy solution on I
            # Even if noise is MaxG/MeanG, we run Gr-I to compare its performance.
            t0 = time.time()
            x_greedy_I = k_greedy_ts(I, V, k, B, lazy=True)
            t_gr_I = time.time() - t0
            
            # 3. Create Noisy Influence Function (F)
            F = NoisyInfluenceFunction(I, eps, noise_type, V=V, x_greedy_f=x_greedy_I, seed=run_seed)
            
            # Evaluate Gr-I on F
            val_gr_I = F.evaluate(x_greedy_I)
            run_vals_gr_I.append(val_gr_I)
            
            # 4. Run Greedy on F
            t0 = time.time()
            x_greedy_F = k_greedy_ts(F, V, k, B, lazy=True)
            t_gr_F = time.time() - t0
            val_gr_F = F.evaluate(x_greedy_F)
            run_vals_gr_F.append(val_gr_F)
            
            # 5. Run Random Baseline
            x_random = random_baseline_ts(V, k, B, seed=run_seed)
            val_random = F.evaluate(x_random)
            run_vals_random.append(val_random)
            
            # 6. Run Degree Baseline
            x_degree = degree_baseline_ts(subgraph, k, B, seed=run_seed)
            val_degree = F.evaluate(x_degree)
            run_vals_degree.append(val_degree)
            
            if verbose and run == 0:
                print(f"  [Run 0] Gr-I: {val_gr_I:.2f} ({t_gr_I:.2f}s) | Gr-F: {val_gr_F:.2f} ({t_gr_F:.2f}s) | R: {val_random:.2f} | D: {val_degree:.2f}")
                
        # Aggregate statistics
        mean_gr_I, std_gr_I = np.mean(run_vals_gr_I), np.std(run_vals_gr_I)
        mean_gr_F, std_gr_F = np.mean(run_vals_gr_F), np.std(run_vals_gr_F)
        mean_random, std_random = np.mean(run_vals_random), np.std(run_vals_random)
        mean_degree, std_degree = np.mean(run_vals_degree), np.std(run_vals_degree)
        
        print(f"  Summary -> Gr-I: {mean_gr_I:.2f}±{std_gr_I:.2f} | Gr-F: {mean_gr_F:.2f}±{std_gr_F:.2f} | R: {mean_random:.2f}±{std_random:.2f} | D: {mean_degree:.2f}±{std_degree:.2f}")
        
        results.append({
            vary_param: val,
            "Gr-I_mean": mean_gr_I, "Gr-I_std": std_gr_I,
            "Gr-F_mean": mean_gr_F, "Gr-F_std": std_gr_F,
            "Random_mean": mean_random, "Random_std": std_random,
            "Degree_mean": mean_degree, "Degree_std": std_degree
        })
        
    # Save to CSV
    df = pd.DataFrame(results)
    output_filename = f"influence_vary_{vary_param}_{noise_type}.csv"
    output_path = os.path.join(RESULTS_DIR, output_filename)
    df.to_csv(output_path, index=False)
    print(f"Saved results to {output_path}")
    return df

if __name__ == "__main__":
    # Test execution
    run_experiment(noise_type="AG", vary_param="k", max_nodes=100, num_simulations=10, n_runs=2)
