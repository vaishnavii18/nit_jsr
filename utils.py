# utils.py
import numpy as np

class TrustScoreCalculator:
    def __init__(self, n):
        self.trust_history = {i: [] for i in range(n)}
        self.loss_history = {i: [] for i in range(n)}

    def compute_trust(self, cid, dq, disc, total, loss, prev=None):
        dq_score = float(np.clip(dq, 0, 1))
        rel_score = 1.0 - (disc / total) if total > 0 else 1.0
        
        perf = 0.5
        if prev and prev > 0:
            perf = float(np.clip(0.5 + (prev - loss) / prev, 0, 1))

        self.loss_history[cid].append(loss)
        
        cons = 0.5
        if len(self.loss_history[cid]) >= 3:
            r = self.loss_history[cid][-3:]
            cv = np.std(r) / (np.mean(r) + 1e-8)
            cons = float(np.clip(1 - cv, 0, 1))

        trust = float(np.clip(0.25*dq_score + 0.30*rel_score + 0.25*perf + 0.20*cons, 0, 1))
        self.trust_history[cid].append(trust)
        return trust