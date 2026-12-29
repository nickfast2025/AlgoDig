"""CPU control for Fisher Words. The caller supplies the split and raw cepstra."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fisher_words import features


class Digits(nn.Module):
    """Same bidirectional GRU and readout as digs/001-fisher/replication/gru.py."""

    def __init__(self, d=20, h=48):
        super().__init__()
        self.rnn = nn.GRU(d, h, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.LayerNorm(4 * h), nn.Dropout(.25),
                                  nn.Linear(4 * h, 10))

    def forward(self, x):
        z = self.rnn(x)[0]
        return self.head(torch.cat([z.mean(1), z.amax(1)], dim=-1))


def predict_gru(train, labels, test, seed):
    """Fit from scratch on the training speakers and predict unlabeled clips."""
    labels = np.asarray(labels)
    if (labels.shape != (len(train),) or labels.dtype.kind not in 'iu'
            or not np.array_equal(np.unique(labels), np.arange(10))):
        raise ValueError("Training labels must cover digits 0 through 9")

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(int(seed))
    p = features(train)
    center = p.mean(axis=(0, 1))
    scale = p.std(axis=(0, 1)) + 1e-6
    x = torch.from_numpy(((p - center) / scale).astype(np.float32))
    y = torch.from_numpy(labels.astype(np.int64))
    net = Digits().cpu()
    opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.01)
    epochs = 22
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00035)
    net.train()
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(128):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(x[batch]), y[batch], label_smoothing=.03)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
            opt.step()
        schedule.step()

    z = torch.from_numpy(((features(test) - center) / scale).astype(np.float32))
    net.eval()
    with torch.inference_mode():
        return torch.cat([net(b).argmax(1) for b in z.split(128)]).numpy()
