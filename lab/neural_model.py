import gc

import numpy as np

EPOCHS = 12
BATCH_SIZE = 64
SEED = 23


def network(features):
    from torch import nn

    return nn.Sequential(
        nn.Conv1d(features, 16, 3), nn.ReLU(), nn.Conv1d(16, 16, 3), nn.ReLU(),
        nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(16, 1),
    )


def _fit(samples, split, device, check):
    import torch
    from torch import nn

    check()
    torch.manual_seed(SEED)
    if device == "cpu":
        torch.set_num_threads(2)
    train, validation, test = (split[name] for name in ("train", "validation", "test"))
    train_values = samples.sequences[train]
    center = train_values.mean(axis=(0, 1))
    spread = train_values.std(axis=(0, 1))
    spread[spread < 1e-8] = 1
    normalized = (samples.sequences - center) / spread
    x = torch.from_numpy(normalized.transpose(0, 2, 1).copy()).to(device)
    y = torch.from_numpy(samples.target.astype(np.float32)).to(device)
    net = network(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
    loss = nn.BCEWithLogitsLoss()
    best_loss, best, best_epoch = float("inf"), None, 0
    rng = np.random.default_rng(SEED)
    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(train)
        net.train()
        for start in range(0, len(order), BATCH_SIZE):
            check()
            batch = order[start:start + BATCH_SIZE]
            optimizer.zero_grad()
            error = loss(net(x[batch]).squeeze(1), y[batch])
            error.backward()
            optimizer.step()
        net.eval()
        with torch.inference_mode():
            val_loss = float(loss(net(x[validation]).squeeze(1), y[validation]))
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
    if best is None:
        raise RuntimeError("CNN validation loss is not finite")
    check()
    net.load_state_dict(best)
    with torch.inference_mode():
        scores = torch.sigmoid(net(x[test]).squeeze(1)).cpu().numpy()
    artifact = {"mean": center.tolist(), "scale": spread.tolist(), "epoch": best_epoch,
                "weights": {key: value.tolist() for key, value in best.items()}}
    return scores, artifact, torch.__version__


def fit_neural(samples, split, requested, check):
    import torch

    device = "cpu"
    note = None
    if requested == "auto":
        try:
            if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 512 * 1024**2:
                device = "cuda"
            else:
                note = "Для CNN выбран CPU. CUDA недоступна или свободно менее 512 МиБ VRAM."
        except RuntimeError:
            note = "Для CNN выбран CPU после ошибки проверки CUDA."
    try:
        scores, artifact, version = _fit(samples, split, device, check)
        return scores, artifact, version, device, note
    except torch.cuda.OutOfMemoryError:
        if device != "cuda":
            raise
    # Clear CUDA allocations after the failed call has unwound its stack.
    gc.collect()
    torch.cuda.empty_cache()
    scores, artifact, version = _fit(samples, split, "cpu", check)
    return scores, artifact, version, "cpu", "CNN перенесена на CPU после исчерпания VRAM."
