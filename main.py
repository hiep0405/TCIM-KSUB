import argparse
import sys
import os

# Ensure project directories are in path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from experiments.run_influence_experiment import run_experiment as run_influence
from experiments.run_sensor_experiment import run_experiment as run_sensor
from experiments.plot_results import generate_all_plots

def main():
    parser = argparse.ArgumentParser(description="Reproduce experiments for 'Maximizing Approximately k-Submodular Functions' (Zheng et al., 2021).")
    parser.add_argument("--experiment", choices=["influence", "sensor", "all"], default="all",
                        help="Which experiment to run: influence maximization, sensor placement, or all.")
    parser.add_argument("--noise", choices=["AG", "MeanG", "MaxG", "all"], default="all",
                        help="Noise generation method: AG, MeanG, MaxG, or all.")
    parser.add_argument("--vary", choices=["k", "b", "B", "epsilon", "all"], default="all",
                        help="Parameter to vary: k, b/B, epsilon, or all.")
    parser.add_argument("--max-nodes", type=int, default=1000,
                        help="Maximum nodes to use in the social graph subgraph (default: 1000).")
    parser.add_argument("--num-simulations", type=int, default=50,
                        help="Number of Monte Carlo simulations for influence spread (default: 50).")
    parser.add_argument("--runs", type=int, default=10,
                        help="Number of random runs for averaging results (default: 10).")
    parser.add_argument("--plot-only", action="store_true",
                        help="If set, only generates plots from existing CSV results without running experiments.")

    args = parser.parse_args()

    if args.plot_only:
        print("Generating plots from existing CSV results...")
        generate_all_plots()
        print("Done plotting.")
        return

    # Determine noise types to execute
    noises = ["AG", "MeanG", "MaxG"] if args.noise == "all" else [args.noise]

    # Run experiments
    if args.experiment in ["sensor", "all"]:
        # Sensor Placement
        varies = ["k", "b", "epsilon"] if args.vary == "all" else [args.vary]
        for noise in noises:
            for vary in varies:
                if vary == "B":  # Map B to b for sensor placement
                    vary_sensor = "b"
                else:
                    vary_sensor = vary
                
                # Check compatibility of parameter variations
                if vary_sensor in ["k", "b", "epsilon"]:
                    run_sensor(
                        noise_type=noise,
                        vary_param=vary_sensor,
                        n_runs=args.runs,
                        verbose=True
                    )

    if args.experiment in ["influence", "all"]:
        # Influence Maximization
        varies = ["k", "B", "epsilon"] if args.vary == "all" else [args.vary]
        for noise in noises:
            for vary in varies:
                if vary == "b":  # Map b to B for influence maximization
                    vary_influence = "B"
                else:
                    vary_influence = vary
                
                # Check compatibility
                if vary_influence in ["k", "B", "epsilon"]:
                    run_influence(
                        noise_type=noise,
                        vary_param=vary_influence,
                        max_nodes=args.max_nodes,
                        num_simulations=args.num_simulations,
                        n_runs=args.runs,
                        verbose=True
                    )

    print("\nExperiments complete! Generating plots...")
    generate_all_plots()
    print("All tasks completed successfully!")

if __name__ == "__main__":
    main()
