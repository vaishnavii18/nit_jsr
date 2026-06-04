import torch
import torch.optim as optim
import torch.nn as nn
import copy
import time
import psutil
import numpy as np
from torch.utils.data import DataLoader

class FLClient:
    def __init__(self, cid, loader, model, device):
        self.cid = cid
        self.loader = loader
        self.model = copy.deepcopy(model)
        self.device = device
        self.train_loss = []
        self.disc_count = 0
        self.total_rounds = 0
        self.comm = 0
        self.data_quality = self._calculate_data_quality()

    def _calculate_data_quality(self):
        try:
            labels = []
            for _, y in self.loader:
                labels.extend(y.numpy())
            u = len(np.unique(np.array(labels))) / 10.0
            s = min(len(self.loader.dataset) / 1000.0, 1.0)
            return (u + s) / 2.0
        except:
            return 0.5

    def train(self, global_weights, disconnect=False):
        self.total_rounds += 1
        if disconnect:
            self.disc_count += 1
            return None, {'loss': 999, 'accuracy': 0, 'cpu': 0, 'ram': 0, 'time': 0}

        self.model.load_state_dict(global_weights)
        self.model.to(self.device)
        self.model.train()

        optimizer = optim.SGD(self.model.parameters(), lr=0.01, momentum=0.9)
        criterion = nn.CrossEntropyLoss()

        t0 = time.time()
        cpu0 = psutil.cpu_percent(interval=None)
        ram0 = psutil.virtual_memory().used / (1024 ** 2)

        loss_sum = correct = total = 0
        for _ in range(3):  # LOCAL_EPOCHS
            for X, y in self.loader:
                X, y = X.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                output = self.model(X)
                loss = criterion(output, y)
                loss.backward()
                optimizer.step()

                loss_sum += loss.item()
                correct += (output.argmax(1) == y).sum().item()
                total += y.size(0)

        avg_loss = loss_sum / len(self.loader)
        self.train_loss.append(avg_loss)

        # Communication cost (MB)
        self.comm = sum(v.numel() * 4 for v in self.model.state_dict().values()) / (1024 * 1024)

        return self.model.state_dict(), {
            'loss': avg_loss,
            'accuracy': correct / total,
            'cpu': (cpu0 + psutil.cpu_percent(interval=None)) / 2,
            'ram': psutil.virtual_memory().used / (1024 ** 2) - ram0,
            'time': time.time() - t0
        }