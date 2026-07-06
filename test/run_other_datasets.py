import os
import sys
import time
import heapq
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd

# Ensure project directories are in path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from tcim_comparison import (
    load_snap_graph, extract_subgraph, KSubmodularState, KSubmodularFunction,
    CompetitiveInfluenceFunction, k_greedy_ts_with_history,
    nsga2_solver, evaluate_competitive_spread, HAS_TORCH, DEVICE
)
# We import selfish_round_robin_greedy_lazy_with_history directly from tcim_comparison
from tcim_comparison import selfish_round_robin_greedy_lazy_with_history

from tcim_ris_comparison import (
    CompetitiveRISInfluenceFunction, k_greedy_ts_with_history_ris,
    selfish_round_robin_greedy_lazy_with_history_ris, nsga2_solver_ris,
    evaluate_spread_ris, generate_rr_sets
)

if HAS_TORCH:
    import torch

# ----------------------------------------------------------------------
# Custom Subgraph Topology Visualization
# ----------------------------------------------------------------------
def visualize_network_subgraph_custom(G: nx.DiGraph, name_title: str, plot_path: str):
    print(f"Generating network topology visualization for {name_title}...")
    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(G, k=0.15, seed=42)
    degrees = dict(G.degree())
    node_sizes = [v * 15 for v in degrees.values()]
    
    nx.draw_networkx_edges(G, pos, alpha=0.15, edge_color='#888888', arrowsize=8)
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=list(degrees.values()), 
                           cmap=plt.cm.viridis, alpha=0.85)
    
    plt.title(f"{name_title} Social Network Subgraph Topology\n(Node size & color proportional to degree)", fontsize=14, pad=15)
    plt.axis("off")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Successfully generated network visualization to: {plot_path}")


# ----------------------------------------------------------------------
# Custom Subgraph Experiment Runner
# ----------------------------------------------------------------------
def run_comparison_experiment_custom(
    graph_path,
    name_key,
    name_title,
    max_nodes=150,
    num_simulations=50,
    k=3,
    lambdas=[1.5, 1.0, 0.7],
    budgets=[5, 10, 15, 20, 25, 30],
    n_runs=5,
    seed=42
):
    print("\n" + "="*80)
    # Correct capitalization for printing
    print(f"TCIM SUBGRAPH BENCHMARK FOR {name_title.upper()}")
    print("="*80)
    print(f"Loading graph from {graph_path}...")
    G = load_snap_graph(graph_path)
    print(f"Graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
    
    print(f"Extracting connected subgraph of size {max_nodes}...")
    subgraph = extract_subgraph(G, max_nodes, seed=seed)
    V = set(subgraph.nodes())
    adj = {u: list(subgraph.successors(u)) for u in subgraph.nodes()}
    in_degrees = {u: subgraph.in_degree(u) for u in subgraph.nodes()}
    print(f"Subgraph: {len(V)} nodes, {subgraph.number_of_edges()} edges.")
    
    # Save network visualization
    vis_path = f"results/network_visualization_{name_key}.png"
    visualize_network_subgraph_custom(subgraph, name_title, vis_path)

    # Setup PyTorch structures if available
    node_to_idx = None
    adj_matrix_torch = None
    in_degrees_torch = None
    if HAS_TORCH:
        node_to_idx = {node: idx for idx, node in enumerate(sorted(V))}
        N = len(V)
        adj_matrix_np = np.zeros((N, N), dtype=np.float32)
        in_degrees_np = np.zeros(N, dtype=np.float32)
        for u in V:
            u_idx = node_to_idx[u]
            in_degrees_np[u_idx] = in_degrees[u]
            for v in adj[u]:
                v_idx = node_to_idx[v]
                adj_matrix_np[u_idx, v_idx] = 1.0
        adj_matrix_torch = torch.tensor(adj_matrix_np, dtype=torch.float32).to(DEVICE)
        in_degrees_torch = torch.tensor(in_degrees_np, dtype=torch.float32).to(DEVICE)

    # Dicts to collect spreads
    results_ksub = {B: [] for B in budgets}
    results_selfish = {B: [] for B in budgets}
    results_nsga = {B: [] for B in budgets}
    
    # Dicts to collect execution times
    times_ksub = {B: [] for B in budgets}
    times_selfish = {B: [] for B in budgets}
    times_nsga = {B: [] for B in budgets}
    
    max_B = max(budgets)
    
    for run in range(n_runs):
        run_seed = seed + run * 37
        print(f"\n--- Running Independent Run {run + 1}/{n_runs} ---")
        
        # 1. k-Submodular Optimization
        print("  Running k-Submodular Global Greedy...")
        t0 = time.time()
        F = CompetitiveInfluenceFunction(
            adj, in_degrees, k, lambdas, num_simulations, run_seed,
            HAS_TORCH, DEVICE, node_to_idx, adj_matrix_torch, in_degrees_torch
        )
        history_ksub = k_greedy_ts_with_history(F, V, k, max_B, budgets)
        t_run_ksub = time.time() - t0
        print(f"  Completed k-Submodular Greedy")
        
        # Record spreads and times
        last_ksub_state = KSubmodularState(k)
        for B in sorted(budgets):
            if B in history_ksub:
                last_ksub_state = history_ksub[B]
            t0 = time.time()
            _, val_ksub = evaluate_competitive_spread(
                adj, in_degrees, last_ksub_state, lambdas, num_simulations, run_seed,
                HAS_TORCH, DEVICE, node_to_idx, adj_matrix_torch, in_degrees_torch
            )
            eval_time = time.time() - t0
            results_ksub[B].append(val_ksub)
            times_ksub[B].append((t_run_ksub * (B / max_B)) + eval_time)
            
        # 2. Multi-Objective Selfish Greedy
        print("  Running Multi-Objective Selfish Greedy...")
        t0 = time.time()
        history_selfish = selfish_round_robin_greedy_lazy_with_history(
            adj, in_degrees, k, lambdas, max_B, budgets, num_simulations, run_seed,
            HAS_TORCH, DEVICE, node_to_idx, adj_matrix_torch, in_degrees_torch
        )
        t_run_selfish = time.time() - t0
        print(f"  Completed Selfish Greedy")
        
        last_selfish_state = KSubmodularState(k)
        for B in sorted(budgets):
            if B in history_selfish:
                last_selfish_state = history_selfish[B]
            t0 = time.time()
            _, val_selfish = evaluate_competitive_spread(
                adj, in_degrees, last_selfish_state, lambdas, num_simulations, run_seed,
                HAS_TORCH, DEVICE, node_to_idx, adj_matrix_torch, in_degrees_torch
            )
            eval_time = time.time() - t0
            results_selfish[B].append(val_selfish)
            times_selfish[B].append((t_run_selfish * (B / max_B)) + eval_time)
            
        # 3. NSGA-II Solver
        print("  Running NSGA-II Solver...")
        for B in budgets:
            t0 = time.time()
            best_nsga_state, val_nsga = nsga2_solver(
                adj, in_degrees, k, lambdas, B, pop_size=20, n_generations=12, num_simulations=num_simulations, seed=run_seed,
                has_torch=HAS_TORCH, device=DEVICE, node_to_idx=node_to_idx, adj_matrix_torch=adj_matrix_torch, in_degrees_torch=in_degrees_torch
            )
            t_run_nsga = time.time() - t0
            results_nsga[B].append(val_nsga)
            times_nsga[B].append(t_run_nsga)
        print(f"  Completed NSGA-II")

    # Aggregate means
    final_ksub_means = [np.mean(results_ksub[B]) for B in budgets]
    final_selfish_means = [np.mean(results_selfish[B]) for B in budgets]
    final_nsga_means = [np.mean(results_nsga[B]) for B in budgets]
    
    final_ksub_times = [np.mean(times_ksub[B]) for B in budgets]
    final_selfish_times = [np.mean(times_selfish[B]) for B in budgets]
    final_nsga_times = [np.mean(times_nsga[B]) for B in budgets]
    
    # Aggregate standard deviations
    final_ksub_stds = [np.std(results_ksub[B]) for B in budgets]
    final_selfish_stds = [np.std(results_selfish[B]) for B in budgets]
    final_nsga_stds = [np.std(results_nsga[B]) for B in budgets]

    print("\n" + "="*60)
    print(f"FINAL RESULTS TABLE FOR {name_title.upper()}")
    print("="*60)
    print(f"{'B':<4} | {'k-Submodular':<18} | {'Selfish MO':<18} | {'NSGA-II':<18} | {'Improve (k-Sub/NSGA)':<22}")
    print("-" * 88)
    for idx, B in enumerate(budgets):
        imp = ((final_ksub_means[idx] - final_nsga_means[idx]) / final_nsga_means[idx]) * 100 if final_nsga_means[idx] > 0 else 0.0
        print(f"{B:<4} | {final_ksub_means[idx]:>6.2f} ±{final_ksub_stds[idx]:<8.2f} | {final_selfish_means[idx]:>6.2f} ±{final_selfish_stds[idx]:<8.2f} | {final_nsga_means[idx]:>6.2f} ±{final_nsga_stds[idx]:<8.2f} | {imp:>+20.2f}%")

    # Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Subplot 1: Expected Spread
    ax1.plot(budgets, final_ksub_means, marker='o', linewidth=2.5, color='#1f77b4', label='k-Submodular Global Greedy')
    ax1.plot(budgets, final_selfish_means, marker='s', linewidth=2.5, color='#ff7f0e', label='Multi-Objective Selfish Greedy')
    ax1.plot(budgets, final_nsga_means, marker='^', linewidth=2.5, color='#2ca02c', label='NSGA-II Multi-Objective')
    ax1.set_xlabel('Seed Budget (B)', fontsize=12)
    ax1.set_ylabel('Weighted Expected Influence Spread', fontsize=12)
    ax1.set_title('Performance Comparison: Expected Spread', fontsize=13, pad=10)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(fontsize=10)
    
    # Subplot 2: Running Runtimes
    ax2.plot(budgets, final_ksub_times, marker='o', linewidth=2.5, color='#1f77b4', label='k-Submodular Global Greedy')
    ax2.plot(budgets, final_selfish_times, marker='s', linewidth=2.5, color='#ff7f0e', label='Multi-Objective Selfish Greedy')
    ax2.plot(budgets, final_nsga_times, marker='^', linewidth=2.5, color='#2ca02c', label='NSGA-II Multi-Objective')
    ax2.set_xlabel('Seed Budget (B)', fontsize=12)
    ax2.set_ylabel('Computation Runtime (Seconds)', fontsize=12)
    ax2.set_title('Computational Cost Comparison: Runtime', fontsize=13, pad=10)
    ax2.set_yscale('log')
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(fontsize=10)
    
    plt.suptitle(f'TCIM Solver Benchmarks: {name_title} Subgraph', fontsize=15, y=0.98)
    plt.tight_layout()
    
    plot_path = f"results/tcim_comparison_plot_{name_key}.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nSuccessfully generated and saved comparison plots to: {plot_path}")
    
    # Save results as CSV
    df_results = pd.DataFrame({
        'Budget': budgets,
        'k-Submodular': final_ksub_means,
        'Selfish_MO': final_selfish_means,
        'NSGA-II': final_nsga_means,
        'k-Submodular_Std': final_ksub_stds,
        'Selfish_MO_Std': final_selfish_stds,
        'NSGA-II_Std': final_nsga_stds,
        'k-Submodular_Time': final_ksub_times,
        'Selfish_MO_Time': final_selfish_times,
        'NSGA-II_Time': final_nsga_times
    })
    csv_path = f"results/tcim_comparison_results_{name_key}.csv"
    df_results.to_csv(csv_path, index=False)
    print(f"Successfully saved results table to: {csv_path}")


# ----------------------------------------------------------------------
# Custom Full Graph RIS Scaling Benchmark Runner
# ----------------------------------------------------------------------
def run_ris_benchmark_custom(
    graph_path,
    name_key,
    name_title,
    num_rr_sets=10000,
    k=3,
    lambdas=[1.5, 1.0, 0.7],
    budgets=[5, 10, 15, 20, 25, 30],
    n_runs=5,
    seed=42
):
    print("\n" + "="*80)
    print(f"COMPETITIVE RIS SCALING TEST ON FULL {name_title.upper()} GRAPH")
    print("="*80)
    print(f"Loading directed graph from {graph_path}...")
    G = load_snap_graph(graph_path)
    N = G.number_of_nodes()
    in_degrees = {u: G.in_degree(u) for u in G.nodes()}
    print(f"Graph loaded successfully: {N} nodes, {G.number_of_edges()} edges.")
    
    print("Transposing graph for reverse BFS...")
    G_transposed = G.reverse()
    
    # Dicts to collect spreads
    results_ksub = {B: [] for B in budgets}
    results_selfish = {B: [] for B in budgets}
    results_nsga = {B: [] for B in budgets}
    
    # Dicts to collect execution times
    times_ksub = {B: [] for B in budgets}
    times_selfish = {B: [] for B in budgets}
    times_nsga = {B: [] for B in budgets}
    
    max_B = max(budgets)
    
    for run in range(n_runs):
        run_seed = seed + run * 37
        print(f"\n--- Running Independent Run {run + 1}/{n_runs} ---")
        
        # 0. Generate RR Sets for this run
        rr_sets = generate_rr_sets(G_transposed, in_degrees, k, num_rr_sets, run_seed)
        
        # Count node frequencies in the generated RR sets
        node_counts = {}
        for R in rr_sets:
            for u in R:
                node_counts[u] = node_counts.get(u, 0) + 1
        
        # Sort nodes by frequency descending and select the top 1,000
        sorted_nodes = sorted(node_counts.items(), key=lambda x: x[1], reverse=True)
        top_candidates = [node for node, count in sorted_nodes[:1000]]
        V_candidates = set(top_candidates)
        V_candidates_list = list(V_candidates)
        print(f"  Total unique nodes visited in RR sets: {len(node_counts)}")
        print(f"  Selected top 1,000 candidates based on frequency in RR sets.")
        
        # 1. k-Submodular Optimization
        print("  Running RIS-based k-Submodular Global Greedy...")
        t0 = time.time()
        F = CompetitiveRISInfluenceFunction(rr_sets, lambdas, N)
        history_ksub = k_greedy_ts_with_history_ris(F, V_candidates, k, max_B, budgets)
        t_run_ksub = time.time() - t0
        print(f"  Completed k-Submodular Greedy in {t_run_ksub:.2f}s")
        
        last_ksub_state = KSubmodularState(k)
        for B in sorted(budgets):
            if B in history_ksub:
                last_ksub_state = history_ksub[B]
            t0 = time.time()
            val_ksub = evaluate_spread_ris(last_ksub_state, rr_sets, lambdas, N)
            eval_time = time.time() - t0
            results_ksub[B].append(val_ksub)
            times_ksub[B].append((t_run_ksub * (B / max_B)) + eval_time)
            
        # 2. Multi-Objective Selfish Greedy
        print("  Running RIS-based Multi-Objective Selfish Greedy...")
        t0 = time.time()
        history_selfish = selfish_round_robin_greedy_lazy_with_history_ris(
            rr_sets, V_candidates, k, lambdas, max_B, budgets, N
        )
        t_run_selfish = time.time() - t0
        print(f"  Completed Selfish Greedy in {t_run_selfish:.2f}s")
        
        last_selfish_state = KSubmodularState(k)
        for B in sorted(budgets):
            if B in history_selfish:
                last_selfish_state = history_selfish[B]
            t0 = time.time()
            val_selfish = evaluate_spread_ris(last_selfish_state, rr_sets, lambdas, N)
            eval_time = time.time() - t0
            results_selfish[B].append(val_selfish)
            times_selfish[B].append((t_run_selfish * (B / max_B)) + eval_time)
            
        # 3. NSGA-II Solver
        print("  Running RIS-based NSGA-II Solver...")
        for B in budgets:
            t0 = time.time()
            _, val_nsga = nsga2_solver_ris(
                rr_sets, V_candidates_list, k, lambdas, B, pop_size=20, n_generations=12, N=N, seed=run_seed
            )
            t_run_nsga = time.time() - t0
            results_nsga[B].append(val_nsga)
            times_nsga[B].append(t_run_nsga)
        print("  Completed NSGA-II")

    # Aggregate means
    final_ksub_means = [np.mean(results_ksub[B]) for B in budgets]
    final_selfish_means = [np.mean(results_selfish[B]) for B in budgets]
    final_nsga_means = [np.mean(results_nsga[B]) for B in budgets]
    
    final_ksub_times = [np.mean(times_ksub[B]) for B in budgets]
    final_selfish_times = [np.mean(times_selfish[B]) for B in budgets]
    final_nsga_times = [np.mean(times_nsga[B]) for B in budgets]
    
    # Aggregate standard deviations
    final_ksub_stds = [np.std(results_ksub[B]) for B in budgets]
    final_selfish_stds = [np.std(results_selfish[B]) for B in budgets]
    final_nsga_stds = [np.std(results_nsga[B]) for B in budgets]

    print("\n" + "="*60)
    print(f"FINAL SCALING RESULTS TABLE FOR {name_title.upper()} (FULL GRAPH)")
    print("="*60)
    print(f"{'B':<4} | {'k-Submodular':<18} | {'Selfish MO':<18} | {'NSGA-II':<18} | {'Improve (k-Sub/NSGA)':<22}")
    print("-" * 88)
    for idx, B in enumerate(budgets):
        imp = ((final_ksub_means[idx] - final_nsga_means[idx]) / final_nsga_means[idx]) * 100 if final_nsga_means[idx] > 0 else 0.0
        print(f"{B:<4} | {final_ksub_means[idx]:>6.2f} ±{final_ksub_stds[idx]:<8.2f} | {final_selfish_means[idx]:>6.2f} ±{final_selfish_stds[idx]:<8.2f} | {final_nsga_means[idx]:>6.2f} ±{final_nsga_stds[idx]:<8.2f} | {imp:>+20.2f}%")

    # Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Subplot 1: Expected Spread
    ax1.plot(budgets, final_ksub_means, marker='o', linewidth=2.5, color='#1f77b4', label='k-Submodular Global Greedy')
    ax1.plot(budgets, final_selfish_means, marker='s', linewidth=2.5, color='#ff7f0e', label='Multi-Objective Selfish Greedy')
    ax1.plot(budgets, final_nsga_means, marker='^', linewidth=2.5, color='#2ca02c', label='NSGA-II Multi-Objective')
    ax1.set_xlabel('Seed Budget (B)', fontsize=12)
    ax1.set_ylabel('Weighted Expected Influence Spread', fontsize=12)
    ax1.set_title('Expected Spread on Full Graph', fontsize=13, pad=10)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(fontsize=10)
    
    # Subplot 2: Runtimes
    ax2.plot(budgets, final_ksub_times, marker='o', linewidth=2.5, color='#1f77b4', label='k-Submodular Global Greedy')
    ax2.plot(budgets, final_selfish_times, marker='s', linewidth=2.5, color='#ff7f0e', label='Multi-Objective Selfish Greedy')
    ax2.plot(budgets, final_nsga_times, marker='^', linewidth=2.5, color='#2ca02c', label='NSGA-II Multi-Objective')
    ax2.set_xlabel('Seed Budget (B)', fontsize=12)
    ax2.set_ylabel('Computation Runtime (Seconds)', fontsize=12)
    ax2.set_title('Computational Cost Comparison (Log scale)', fontsize=13, pad=10)
    ax2.set_yscale('log')
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(fontsize=10)
    
    plt.suptitle(f'TCIM RIS Scaling Benchmarks on Full {name_title} Graph ({N:,} Nodes)', fontsize=15, y=0.98)
    plt.tight_layout()
    
    plot_path = f"results/tcim_ris_comparison_plot_{name_key}.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nSuccessfully generated and saved comparison plots to: {plot_path}")
    
    # Save CSV results
    df_results = pd.DataFrame({
        'Budget': budgets,
        'k-Submodular': final_ksub_means,
        'Selfish_MO': final_selfish_means,
        'NSGA-II': final_nsga_means,
        'k-Submodular_Std': final_ksub_stds,
        'Selfish_MO_Std': final_selfish_stds,
        'NSGA-II_Std': final_nsga_stds,
        'k-Submodular_Time': final_ksub_times,
        'Selfish_MO_Time': final_selfish_times,
        'NSGA-II_Time': final_nsga_times
    })
    csv_path = f"results/tcim_ris_results_{name_key}.csv"
    df_results.to_csv(csv_path, index=False)
    print(f"Successfully saved results table to: {csv_path}")


# ----------------------------------------------------------------------
# Main Execution
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # We define datasets to run on
    dataset_dir = r"c:\Users\HIEPHIEP\Downloads\NCKH-RESEACRH\dataset"
    datasets = [
        {
            "path": os.path.join(dataset_dir, "soc-Slashdot0902.txt.gz"),
            "name_key": "slashdot",
            "name_title": "Slashdot"
        },
        {
            "path": os.path.join(dataset_dir, "soc-sign-Slashdot090221.txt.gz"),
            "name_key": "slashdot_sign",
            "name_title": "Signed Slashdot"
        }
    ]
    
    # Run custom comparison benchmarks for the remaining 2 datasets
    # Using n_runs=3 and num_simulations=30 for faster runs while ensuring stability
    for dataset in datasets:
        print(f"\nRunning Subgraph Benchmark for: {dataset['name_title']}")
        run_comparison_experiment_custom(
            graph_path=dataset["path"],
            name_key=dataset["name_key"],
            name_title=dataset["name_title"],
            max_nodes=150,
            num_simulations=50,
            n_runs=5,
            seed=42
        )
        
        print(f"\nRunning Full Graph RIS Benchmark for: {dataset['name_title']}")
        run_ris_benchmark_custom(
            graph_path=dataset["path"],
            name_key=dataset["name_key"],
            name_title=dataset["name_title"],
            num_rr_sets=10000,
            n_runs=5,
            seed=42
        )
        
    print("\nAll custom experiments completed successfully!")
