"""Keep the ML Deformer's training data on the graphics card, with the same batches in the same order.

Epic's Neural Morph and Vertex Delta loops build a new DataLoader iterator every step, copy 128 poses out of a memory-mapped file one by one and
upload them. The card then mostly waits. This stands in for that DataLoader when the samples take at most half of the card's free memory: same random
numbers, same batches, an index on the card. Otherwise, or when the loader is anyone else's, torch's own DataLoader is used.
"""
import numpy as np
import torch
import torch.utils.data as data

_torch_loader = data.DataLoader
SHARE = 0.5  # of the free card memory; the network and its gradients come after the data


class DeviceLoader:
    def __init__(self, dataset, batch_size, shuffle):
        self.n, self.batch, self.shuffle = len(dataset), batch_size, shuffle
        self.x, self.y = tensors(dataset); self.numbered = len(dataset[0]) == 3  # Neural Morph also wants the sample numbers

    def __len__(self): return -(-self.n // self.batch)

    def __iter__(self):
        torch.empty((), dtype=torch.int64).random_()  # DataLoader draws its workers' base seed first
        if self.shuffle:  # as RandomSampler: a seed from the global generator, then one permutation
            g = torch.Generator(); g.manual_seed(int(torch.empty((), dtype=torch.int64).random_().item())); order = torch.randperm(self.n, generator=g)
        else: order = torch.arange(self.n)
        for i in range(0, self.n, self.batch):
            pick = order[i:i + self.batch]; on = pick.to(self.x.device)
            x, y = self.x.index_select(0, on), self.y.index_select(0, on); yield (x, y, pick.tolist()) if self.numbered else (x, y)


def tensors(dataset):
    if not hasattr(dataset, "_on_device"):
        dataset._on_device = tuple(torch.from_numpy(np.ascontiguousarray(a)).to(dataset.device) for a in (dataset.inputs, dataset.outputs))
    return dataset._on_device


def fits(dataset):
    if hasattr(dataset, "_on_device"): return True
    if not torch.cuda.is_available() or not str(dataset.device).startswith("cuda"): return False
    return dataset.inputs.nbytes + dataset.outputs.nbytes < SHARE * torch.cuda.mem_get_info(torch.device(dataset.device))[0]


def known(dataset, collate_fn):
    """Epic's dataset, whose batch is its inputs, its outputs and, for Neural Morph, the sample numbers. Tried on the first sample: a namesake
    whose collate does anything else keeps torch's loader."""
    if type(dataset).__name__ != "TensorUploadDataset" or getattr(collate_fn, "__self__", None) is not dataset or not all(hasattr(dataset, k) for k in ("inputs", "outputs", "device")): return False
    if not len(dataset) or len(dataset[0]) not in (2, 3): return False
    got = collate_fn([dataset[0]]); want = [torch.from_numpy(np.array(a[:1])) for a in (dataset.inputs, dataset.outputs)]
    return len(got) == len(dataset[0]) and all(torch.is_tensor(g) and g.dtype == w.dtype and torch.equal(g.cpu(), w) for g, w in zip(got, want)) and (len(got) == 2 or list(got[2]) == [0])


class Loader(_torch_loader):
    """A real DataLoader class, so that isinstance and subclasses elsewhere in the process go on working."""
    def __new__(cls, dataset, batch_size=1, shuffle=False, *rest, collate_fn=None, **k):
        if cls is Loader and not rest and not k and known(dataset, collate_fn) and fits(dataset): return DeviceLoader(dataset, batch_size, shuffle)
        return super().__new__(cls)


def install(*modules):
    """For the rest of the process. Epic's scripts reload themselves at each training and then take DataLoader from torch again, so torch's name is the
    one to replace."""
    data.DataLoader = Loader
    for m in modules: m.DataLoader = Loader
