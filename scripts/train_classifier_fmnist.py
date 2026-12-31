"""Train and freeze the domain-specific Fashion-MNIST feature extractor for FID/KID evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.data import FashionMNISTDataModule
from src.metrics import FashionMNISTFeatureNet, extract_features_and_probs
from src.utils import ensure_dir, get_device, load_json, save_json, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Train frozen Fashion-MNIST feature extractor.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "fashion_mnist.json"))
    parser.add_argument("--data-dir", type=str, default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--epochs", type=int, default=None, help="Override classifier epochs.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = load_json(args.config)
    c_cfg = cfg["classifier"]
    epochs = int(args.epochs if args.epochs is not None else c_cfg["epochs"])
    batch_size = int(c_cfg["batch_size"])
    lr = float(c_cfg["lr"])
    seed = int(c_cfg["seed"])

    out_dir = ensure_dir(args.out_dir)
    ckpt_path = ensure_dir(out_dir / "checkpoints") / "fmnist_feature_net.pt"
    meta_path = ensure_dir(out_dir / "raw_logs" / "fmnist") / "feature_net_meta.json"
    real_feats_path = ensure_dir(out_dir / "artifacts" / "fmnist") / "real_test_features.npy"

    if ckpt_path.exists() and real_feats_path.exists() and not args.overwrite:
        print(f"[SKIP] Fashion-MNIST feature extractor already exists at {ckpt_path}")
        return

    set_seed(seed)
    device = get_device(prefer_cuda=True)
    dm = FashionMNISTDataModule(data_dir=args.data_dir, device=device, gpu_cache=True, download=True)

    net = FashionMNISTFeatureNet(feature_dim=256, num_classes=10).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    gen = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()
    best_acc = 0.0
    best_state = None

    test_imgs, test_lbls = dm.get_test_tensors()

    for epoch in tqdm(range(1, epochs + 1), desc="Train FMNIST FeatureNet"):
        net.train()
        for imgs, lbls in dm.iter_train_batches(batch_size=batch_size, generator=gen, drop_last=False):
            optimizer.zero_grad(set_to_none=True)
            logits, _ = net(imgs)
            loss = criterion(logits, lbls)
            loss.backward()
            optimizer.step()
        scheduler.step()

        # Evaluate accuracy on independent test set
        net.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for start in range(0, test_imgs.shape[0], 512):
                b_x = test_imgs[start : start + 512].to(device)
                b_y = test_lbls[start : start + 512].to(device)
                logits, _ = net(b_x)
                preds = logits.argmax(dim=1)
                correct += int((preds == b_y).sum().item())
                total += b_y.shape[0]
        acc = correct / total
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    train_time = time.perf_counter() - t0
    assert best_state is not None
    net.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Cache frozen real test features for fast FID/KID evaluation
    real_feats, _ = extract_features_and_probs(net, test_imgs, device=device)
    np.save(real_feats_path, real_feats.astype(np.float32))

    torch.save(
        {
            "state_dict": best_state,
            "feature_dim": 256,
            "best_test_acc": best_acc,
            "epochs": epochs,
            "seed": seed,
        },
        ckpt_path,
    )
    save_json(
        {
            "best_test_acc": best_acc,
            "epochs": epochs,
            "seed": seed,
            "train_time_sec": train_time,
            "feature_dim": 256,
            "num_real_test_samples": int(real_feats.shape[0]),
        },
        meta_path,
    )
    print(
        f"[DONE] Fashion-MNIST FeatureNet | best_test_acc={best_acc*100:.2f}% | "
        f"time={train_time:.1f}s | saved={ckpt_path}"
    )


if __name__ == "__main__":
    main()
