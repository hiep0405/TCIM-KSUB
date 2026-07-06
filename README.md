# TCIM-KSUB

This repository contains the source code, datasets, and experimental results for the project:
**Tối đa hóa Ảnh hưởng Cạnh tranh Đa chủ đề trên Mạng Xã hội dưới Khung Lý thuyết Tối ưu hóa k-Submodular Xấp xỉ (TCIM)**

## Project Structure
*   `src/`: Core implementation of the model logic, greedy algorithms, and cascade simulators.
*   `test/`: Benchmark runners for subgraph direct Monte Carlo and full graph Reverse Influence Sampling (RIS).
*   `experiments/`: Plotting tools, configuration tables, and general experiment configurations.
*   `dataset/`: Social network datasets (Epinions, Slashdot, and Signed Slashdot).
*   `results/`: Saved comparison plots, network topology visualizations, and parameter tables.

## How to Run
To execute all benchmarks and generate plots:
```bash
python main.py
```

To run individual custom benchmarks on all three datasets:
```bash
python test/run_other_datasets.py
```
