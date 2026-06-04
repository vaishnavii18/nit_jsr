# server.py
import torch
import copy
import numpy as np

# Changed to absolute import
from utils import TrustScoreCalculator

class FedServer:
    def __init__(self, model, num_clients, use_trust=False):
        self.model = model
        self.num_clients = num_clients
        self.use_trust = use_trust
        self.trust_calc = TrustScoreCalculator(num_clients)

    def aggregate(self, client_weights, client_metrics, clients):
        valid_weights = []
        scores = []

        for i, (w, m) in enumerate(zip(client_weights, client_metrics)):
            if w is None:
                continue
                
            if self.use_trust:
                prev_loss = clients[i].train_loss[-2] if len(clients[i].train_loss) > 1 else None
                trust = self.trust_calc.compute_trust(
                    i, clients[i].data_quality, clients[i].disc_count,
                    clients[i].total_rounds, m['loss'], prev_loss
                )
                if trust < 0.3:
                    print(f" Skipping client {i} (trust={trust:.2f})")
                    continue
                scores.append(trust)
            else:
                scores.append(1.0)
            
            valid_weights.append(w)

        if not valid_weights:
            return

        weights = np.array(scores) / sum(scores)
        averaged = copy.deepcopy(valid_weights[0])

        for key in averaged:
            averaged[key] = torch.zeros_like(averaged[key], dtype=torch.float32)
            for w, wt in zip(valid_weights, weights):
                averaged[key] += wt * w[key].float()

        self.model.load_state_dict(averaged)

    def evaluate(self, test_loader, device):
        self.model.eval()
        criterion = torch.nn.CrossEntropyLoss()
        loss = correct = total = 0

        with torch.no_grad():
            for X, y in test_loader:
                X, y = X.to(device), y.to(device)
                output = self.model(X)
                loss += criterion(output, y).item()
                correct += (output.argmax(1) == y).sum().item()
                total += y.size(0)

        return {'loss': loss / len(test_loader), 'accuracy': correct / total}