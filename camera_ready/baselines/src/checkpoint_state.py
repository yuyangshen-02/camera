"""Save weights, AdamW state and RNG without changing training computations."""
import random
import numpy as np
import torch
from neural_checkpoint import cpu_state


def resumable_state(model, optimizer):
    numpy_state = np.random.get_state()
    return dict(model=cpu_state(model.state_dict()),
                optimizer_state=cpu_state(optimizer.state_dict()),
                rng_state=dict(torch_cpu=torch.get_rng_state(),
                               torch_cuda=torch.cuda.get_rng_state_all(),
                               python=random.getstate(),
                               numpy=dict(algorithm=numpy_state[0], keys=numpy_state[1].tolist(),
                                          position=numpy_state[2], has_gauss=numpy_state[3],
                                          cached_gaussian=numpy_state[4])))
