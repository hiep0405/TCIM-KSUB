import os
import time
import pandas as pd
import numpy as np
from src.sensor.sensor_placement import EntropyFunction, NoisyEntropyFunction
from src.core.greedy_algorithms import k_greedy_is
from src.baselines.baselines import random_baseline_is
from src.config import RESULTS_DIR

def run_experiment(
    n_locations=54,
    noise_type="AG",
    vary_param="b",
    n_runs=10,
    fixed_k=1,
    fixed_b=9,
    fixed_eps=0.3,
    verbose=True
):
    print(f"=== Starting Sensor Placement Experiment (Varying {vary_param}, Noise: {noise_type}) ===")
    
    # Define parameters to test based on variation type
    if vary_param == "k":
        params_to_test = [1, 2, 3]
    elif vary_param == "b":
        params_to_test = [1, 3, 5, 7, 9, 11, 13, 15]
    elif vary_param == "epsilon":
        params_to_test = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
    else:
        raise ValueError(f"Unknown variation parameter: {vary_param}")
        
    results = []
    
    for val in params_to_test:
        # Determine specific parameter set
        k = val if vary_param == "k" else fixed_k
        b = val if vary_param == "b" else fixed_b
        eps = val if vary_param == "epsilon" else fixed_eps
        
        # Budget list for each of the k classes
        B_list = [b] * k
        
        print(f"\n--- Testing: k={k}, b={b}, epsilon={eps:.1f} ---")
        
        run_vals_gr_H = []
        run_vals_gr_H_tilde = []
        run_vals_random = []
        
        for run in range(n_runs):
            run_seed = 200 + run * 61
            
            # 1. Base Entropy Function (H)
            H = EntropyFunction(n_locations=n_locations, k=k, c=1.0, seed=run_seed)
            V = H.get_ground_set()
            
            # 2. Run Greedy on H
            x_greedy_H = k_greedy_is(H, V, k, B_list, lazy=True)
            
            # 3. Create Noisy Entropy Function (H_tilde)
            H_tilde = NoisyEntropyFunction(H, eps, noise_type, V=V, x_greedy_f=x_greedy_H, seed=run_seed)
            
            # Evaluate Gr-H on H_tilde
            val_gr_H = H_tilde.evaluate(x_greedy_H)
            run_vals_gr_H.append(val_gr_H)
            
            # 4. Run Greedy on H_tilde
            x_greedy_H_tilde = k_greedy_is(H_tilde, V, k, B_list, lazy=True)
            val_gr_H_tilde = H_tilde.evaluate(x_greedy_H_tilde)
            run_vals_gr_H_tilde.append(val_gr_H_tilde)
            
            # 5. Run Random Baseline
            x_random = random_baseline_is(V, k, B_list, seed=run_seed)
            val_random = H_tilde.evaluate(x_random)
            run_vals_random.append(val_random)
            
            if verbose and run == 0:
                print(f"  [Run 0] Gr-H: {val_gr_H:.4f} | Gr-H_tilde: {val_gr_H_tilde:.4f} | R: {val_random:.4f}")
                
        # Aggregate statistics
        mean_gr_H, std_gr_H = np.mean(run_vals_gr_H), np.std(run_vals_gr_H)
        mean_gr_H_tilde, std_gr_H_tilde = np.mean(run_vals_gr_H_tilde), np.std(run_vals_gr_H_tilde)
        mean_random, std_random = np.mean(run_vals_random), np.std(run_vals_random)
        
        print(f"  Summary -> Gr-H: {mean_gr_H:.4f}±{std_gr_H:.4f} | Gr-H_tilde: {mean_gr_H_tilde:.4f}±{std_gr_H_tilde:.4f} | R: {mean_random:.4f}±{std_random:.4f}")
        
        results.append({
            vary_param: val,
            "Gr-H_mean": mean_gr_H, "Gr-H_std": std_gr_H,
            "Gr-H_tilde_mean": mean_gr_H_tilde, "Gr-H_tilde_std": std_gr_H_tilde,
            "Random_mean": mean_random, "Random_std": std_random
        })
        
    # Save to CSV
    df = pd.DataFrame(results)
    output_filename = f"sensor_vary_{vary_param}_{noise_type}.csv"
    output_path = os.path.join(RESULTS_DIR, output_filename)
    df.to_csv(output_path, index=False)
    print(f"Saved results to {output_path}")
    return df

if __name__ == "__main__":
    # Test execution
    run_experiment(noise_type="AG", vary_param="k", n_runs=2)
