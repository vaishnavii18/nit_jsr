# main.py
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import json
import os

# Import config AFTER torch is imported
from config import *
from models import get_model
from client import FLClient
from server import FedServer

# Set device after torch is available
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {DEVICE}")

def load_dataset(name):
    if name == 'FashionMNIST':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        trainset = torchvision.datasets.FashionMNIST('./data', train=True, download=True, transform=transform)
        testset = torchvision.datasets.FashionMNIST('./data', train=False, download=True, transform=transform)
    else:  # CIFAR10
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        trainset = torchvision.datasets.CIFAR10('./data', train=True, download=True, transform=transform)
        testset = torchvision.datasets.CIFAR10('./data', train=False, download=True, transform=transform)
    return trainset, testset

def split_data(dataset, n_clients):
    size = len(dataset) // n_clients
    indices = np.random.permutation(len(dataset))
    return [Subset(dataset, indices[i*size:(i+1)*size]) for i in range(n_clients)]

def run_experiment(dataset_name, use_trust=False):
    mode = "Trust-FedAvg" if use_trust else "FedAvg"
    print(f"\n{'='*70}")
    print(f"Running {mode} on {dataset_name}")
    print(f"{'='*70}")

    trainset, testset = load_dataset(dataset_name)
    splits = split_data(trainset, NUM_CLIENTS)
    test_loader = DataLoader(testset, batch_size=128, shuffle=False)

    global_model = get_model(dataset_name).to(DEVICE)
    server = FedServer(global_model, NUM_CLIENTS, use_trust)

    clients = []
    for i in range(NUM_CLIENTS):
        client_model = get_model(dataset_name)
        client_loader = DataLoader(splits[i], batch_size=BATCH_SIZE, shuffle=True)
        clients.append(FLClient(i, client_loader, client_model, DEVICE))

    history = {
        'round': [], 'global_loss': [], 'global_acc': [],
        'avg_cpu': [], 'avg_ram': [], 'total_time': [], 'comm_overhead': []
    }

    for rnd in range(NUM_ROUNDS):
        print(f"Round {rnd+1}/{NUM_ROUNDS}")
        global_weights = server.model.state_dict()
        client_weights = []
        client_metrics = []
        
        round_cpu = []
        round_ram = []
        round_time = []
        round_comm = 0.0

        for i, client in enumerate(clients):
            disconnect = (use_trust and i == 2 and rnd % 4 == 0)
            w, m = client.train(global_weights, disconnect)
            client_weights.append(w)
            client_metrics.append(m)

            if m['time'] > 0:
                round_cpu.append(m['cpu'])
                round_ram.append(m['ram'])
                round_time.append(m['time'])
                round_comm += client.comm
                print(f"  Client {i}: Loss={m['loss']:.3f}, Acc={m['accuracy']:.3f}")

        server.aggregate(client_weights, client_metrics, clients)
        eval_metrics = server.evaluate(test_loader, DEVICE)

        print(f">> Global Accuracy: {eval_metrics['accuracy']:.4f} | Loss: {eval_metrics['loss']:.4f}")

        # === Save all metrics ===
        history['round'].append(rnd + 1)
        history['global_loss'].append(float(eval_metrics['loss']))
        history['global_acc'].append(float(eval_metrics['accuracy']))
        history['avg_cpu'].append(float(np.mean(round_cpu)) if round_cpu else 0.0)
        history['avg_ram'].append(float(np.mean(round_ram)) if round_ram else 0.0)
        history['total_time'].append(float(np.mean(round_time)) if round_time else 0.0)
        history['comm_overhead'].append(float(round_comm))

    # Save results
    with open(f'{RESULTS_DIR}/{mode}_{dataset_name}.json', 'w') as f:
        json.dump(history, f, indent=2)

    print(f"✅ {mode} on {dataset_name} completed!\n")
    return history

if __name__ == "__main__":
    run_experiment('FashionMNIST', use_trust=False)
    run_experiment('FashionMNIST', use_trust=True)
    # run_experiment('CIFAR10', use_trust=False)   # Uncomment later
    
    print("🎉 All experiments completed!")