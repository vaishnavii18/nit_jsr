# FedBench Trust-Federated Learning

A clean implementation of **Federated Learning** with **Trust-Aware Aggregation**, inspired by the FedBench paper (Errico et al., 2026).

## Features
- FedAvg vs Trust-FedAvg
- System-level monitoring (CPU, RAM, Communication)
- Fashion-MNIST dataset
- Modular and easy to extend

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run experiments
python main.py

# 3. Generate plots
python plot_results.py