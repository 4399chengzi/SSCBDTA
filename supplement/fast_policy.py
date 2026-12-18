"""Validation-only policy for the fast revision queue."""
import math
from dataclasses import dataclass, asdict

MAX_EPOCHS = 30
MIN_EPOCHS = 6
PATIENCE = 4
DELTA = .002
LR_FLOOR = 1e-6

@dataclass
class Policy:
    anchor: float = math.inf
    stale: int = 0
    epoch: int = 0

    def observe(self, epoch, mse, lr):
        if epoch != self.epoch + 1 or mse < 0 or not math.isfinite(mse):
            raise ValueError('Invalid epoch or validation MSE')
        self.epoch = epoch
        if mse < self.anchor * (1-DELTA):
            self.anchor = mse
            self.stale = 0
        else:
            self.stale += 1
        if self.stale == 2:
            lr = max(lr*.5, LR_FLOOR)
        return lr

    def stopped(self):
        return self.epoch >= MAX_EPOCHS or (self.epoch >= MIN_EPOCHS and self.stale >= PATIENCE)

    def state(self):
        return asdict(self)

def resume_optimizer(opt,state):
    # Older checkpoints store Adam's step counters on CPU. PyTorch's loader
    # moves those to the corresponding parameter device when fused is set.
    for group in state['param_groups']:
        group.update(fused=True,foreach=False)
    opt.load_state_dict(state)

