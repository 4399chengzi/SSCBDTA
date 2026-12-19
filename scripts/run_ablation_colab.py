"""Colab A100/L4 high-VRAM ablation runner for SSCBDTA (100% matched protocol with local fast_fit.py).

Automatically keeps the full 446M-param decoder + fused Adam optimizer on GPU when >=18 GiB VRAM
is available (A100 40/80GB or L4 22.5GB), yielding ~10x-15x speedup over 8GB local CPU-offloading
while preserving identical split SHA-256, seed, effective batch=256, lr=2e-4, grad clip=5.0,
Plateau schedule, and output schema (final.json + test_*.csv).
"""
import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from lifelines.utils import concordance_index


def setup_paths(repo_root: Path, results_root: Path):
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "supplement"))
    os.chdir(repo_root)
    import partitions

    partitions.BASE = results_root
    return partitions


def save_atomic(obj, path: Path):
    temp = path.with_suffix(".partial")
    torch.save(obj, temp)
    os.replace(temp, path)


def report(file: Path, data: dict):
    line = json.dumps(data, allow_nan=False)
    print(file.parent.name, line, flush=True)
    with file.open("a", encoding="utf-8") as f:
        print(line, file=f)


def run_one_job(
    repo_root: Path,
    results_root: Path,
    dataset: str,
    axis: str,
    variant: str,
    seed: int = 2,
    microbatch: int = 0,
    save_latest: bool = True,
    smoke: bool = False,
):
    partitions = setup_paths(repo_root, results_root)
    from data.data_todo1 import get_rm2
    from fast_policy import DELTA, MAX_EPOCHS, MIN_EPOCHS, PATIENCE, Policy
    from variants import VARIANTS, inputs, network

    assert variant in VARIANTS, f"Unknown variant {variant}"
    out = results_root / ("checks" if smoke else "jobs") / f"{dataset}_{axis}_{variant}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "final.json").exists() and not smoke:
        print(f"[SKIP] {out.name} already has final.json", flush=True)
        return json.loads((out / "final.json").read_text(encoding="utf-8"))

    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)
    use_gpu_opt = vram_gib >= 18.0
    if microbatch <= 0:
        if vram_gib >= 32.0:
            microbatch = 32
        elif vram_gib >= 18.0:
            microbatch = 16
        else:
            microbatch = 8

    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(seed)
    np.random.seed(seed + 1)
    random.seed(seed + 1)

    d, t, i, j, y, (train, val, test), digest = partitions.split(dataset, axis)
    if smoke:
        train = train[:64]
        val = val[:64]
        test = test[:64]

    mean, sd = float(y[train].mean()), float(y[train].std())
    features, stats = inputs(d, t, variant)
    D, T, DM, TM, C, P, CM, PM = features
    di = torch.as_tensor(i, device="cuda")
    tj = torch.as_tensor(j, device="cuda")
    labels = torch.tensor((y - mean) / sd, dtype=torch.float32, device="cuda")

    model = network(variant)
    meta = dict(
        dataset=dataset,
        cold=axis,
        variant=variant,
        seed=seed,
        split=digest,
        params=sum(p.numel() for p in model.parameters()),
        stats=stats,
        center=mean,
        scale=sd,
        torch=str(torch.__version__),
        gpu=gpu_name,
        vram_GiB=round(vram_gib, 2),
        full_gpu_optimizer=use_gpu_opt,
        microbatch=microbatch,
        batch=256,
        lr=2e-4,
        patience=PATIENCE,
        epochs=MAX_EPOCHS,
        min_epochs=MIN_EPOCHS,
        relative_delta=DELTA,
        optimizer="fused Adam",
        schedule="plateau",
    )
    (out / "fast_settings.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[START] {out.name} | GPU={gpu_name} ({vram_gib:.1f} GiB) | gpu_opt={use_gpu_opt} | mb={microbatch}", flush=True)

    # Optimizer setup: full-GPU on A100/L4 (>=18 GiB), CPU-offload fallback on T4 (<18 GiB)
    if use_gpu_opt:
        params = list(model.parameters())
        opt = torch.optim.Adam(params, lr=2e-4, foreach=False, fused=True)
        big = master = cache = None
        errors = None
    else:
        big = model.decoder[0].weight
        big.requires_grad_(False)
        master = torch.nn.Parameter(big.detach().cpu())
        cache = torch.empty((256, big.size(1)), device="cpu", pin_memory=True)
        errors = []
        offset = [0]

        def capture(module, args, output):
            if torch.is_grad_enabled():
                n = len(output)
                cache[offset[0] : offset[0] + n].copy_(args[0].detach(), non_blocking=True)
                offset[0] += n
                output.register_hook(lambda g: errors.append(g.detach()))

        model.decoder[0].register_forward_hook(capture)
        params = [p for p in model.parameters() if p is not big] + [master]
        opt = torch.optim.Adam(params, lr=2e-4, foreach=False, fused=True)

    policy = Policy()
    latest = out / "latest.pt"
    best = float("inf")
    best_epoch = start = 0
    if latest.exists() and not smoke:
        state = torch.load(latest, weights_only=True, map_location="cpu")
        model.load_state_dict(state["model"])
        if not use_gpu_opt:
            master.data.copy_(big)
        opt.load_state_dict(state["opt"])
        policy = Policy(**state["policy"])
        torch.cuda.set_rng_state(state["cuda"])
        start, best, best_epoch = state["epoch"], state["best"], state["best_epoch"]
        del state
        print(f"[RESUME] {out.name} from epoch {start} (best={best:.5f}@{best_epoch})", flush=True)

    def run_batch(idx):
        u, v = di[idx], tj[idx]
        return model(D[u], T[v], DM[u], TM[v], C[u], P[v], CM[u], PM[v]).flatten()

    @torch.no_grad()
    def evaluate(ids, label, ep):
        model.eval()
        preds = torch.cat([run_batch(ids[k : k + microbatch]) for k in range(0, len(ids), microbatch)])
        f = preds.cpu().double().numpy() * sd + mean
        z = y[ids]
        assert np.isfinite(f).all(), "Non-finite prediction"
        np.savetxt(
            out / f"{label}_{ep}.csv",
            np.c_[ids, i[ids], j[ids], z, f],
            delimiter=",",
            header="pair,drug,target,label,prediction",
            comments="",
            fmt=["%d"] * 3 + ["%.14g"] * 2,
        )
        return dict(
            epoch=ep,
            n=len(z),
            mse=float(np.mean((z - f) ** 2)),
            ci=float(concordance_index(z, f)) if np.std(z) > 1e-12 else 0.5,
            rm2=float(get_rm2(z, f)) if (np.std(f) > 1e-12 and np.std(z) > 1e-12) else None,
            pred_sd=float(np.std(f)),
            mean_baseline=float(np.mean((z - mean) ** 2)),
        )

    max_ep = 1 if smoke else MAX_EPOCHS
    for ep in range(start + 1, max_ep + 1):
        if policy.stopped():
            break
        model.train()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        order = np.random.default_rng(seed + 99 + ep).permutation(train)
        loss_sum = 0.0
        for k in range(0, len(order), 256):
            block = order[k : k + 256]
            if not use_gpu_opt:
                offset[0] = 0
                errors.clear()
            subtotal = torch.zeros((), device="cuda")
            for h in range(0, len(block), microbatch):
                ids = block[h : h + microbatch]
                loss = (run_batch(ids) - labels[ids]).square().sum()
                (loss / len(block)).backward()
                subtotal += loss.detach()
            loss_sum += subtotal.item() * (sd**2)
            assert math.isfinite(loss_sum)
            if not use_gpu_opt:
                assert offset[0] == len(block)
                dy = torch.cat(errors).T.contiguous()
                master.grad = torch.empty_like(master)
                for pos in range(0, big.size(1), 65536):
                    sl = slice(pos, pos + 65536)
                    master.grad[:, sl].copy_((dy @ cache[: offset[0], sl].contiguous().cuda()).cpu())
            norm = torch.nn.utils.clip_grad_norm_(params, 5.0, error_if_nonfinite=True, foreach=False)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if not use_gpu_opt:
                big.data.copy_(master)
            n_done = k + len(block)
            if k % 4096 == 0 or n_done == len(train):
                report(
                    out / "progress.jsonl",
                    dict(
                        epoch=ep,
                        done=n_done,
                        total=len(train),
                        train_mse=loss_sum / n_done,
                        grad_norm=float(norm),
                        seconds=time.perf_counter() - begin,
                        GiB=torch.cuda.max_memory_allocated() / (2**30),
                    ),
                )

        train_seconds = time.perf_counter() - begin
        old_lr = opt.param_groups[0]["lr"]
        result = evaluate(val, "valid", ep)
        next_lr = policy.observe(ep, result["mse"], old_lr)
        for group in opt.param_groups:
            group["lr"] = next_lr
        result.update(
            lr=old_lr,
            next_lr=next_lr,
            stale=policy.stale,
            stop=policy.stopped(),
            train_seconds=train_seconds,
            train_mse=loss_sum / len(train),
            allocated_GiB=torch.cuda.max_memory_allocated() / (2**30),
            reserved_GiB=torch.cuda.max_memory_reserved() / (2**30),
        )
        if result["mse"] < best:
            best, best_epoch = result["mse"], ep
            if not smoke:
                save_atomic(model.state_dict(), out / "best.pt")
        if save_latest and not smoke and shutil.disk_usage(out).free > 12 * (1024**3):
            save_atomic(
                dict(
                    epoch=ep,
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    policy=policy.state(),
                    cuda=torch.cuda.get_rng_state(),
                    best=best,
                    best_epoch=best_epoch,
                ),
                latest,
            )
        result.update(best_epoch=best_epoch, seconds=time.perf_counter() - begin)
        report(out / "validation.jsonl", result)
        start = ep

    if not smoke and policy.stopped():
        model.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True))
        final = evaluate(test, "test", best_epoch)
        final.update(stopped_at=start, best_valid_mse=best, reason="budget" if start == MAX_EPOCHS else "plateau")
        (out / "final.tmp").write_text(json.dumps(final, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(out / "final.tmp", out / "final.json")
        # Clean up large latest.pt once final.json is safely written to save Google Drive space
        if latest.exists():
            latest.unlink()
        print(
            f"[FINAL] {out.name} -> test MSE={final['mse']:.4f} | CI={final['ci']:.4f} | "
            f"rm2={final['rm2']:.4f} (best_ep={best_epoch}, stopped={start})",
            flush=True,
        )
        return final
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, required=True)
    p.add_argument("--results-root", type=Path, required=True)
    p.add_argument(
        "--jobs",
        nargs="+",
        required=True,
        help="List of DATASET:AXIS:VARIANT specs, e.g. KIBA:drug:gate KIBA:drug:project",
    )
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--microbatch", type=int, default=0, help="0 = auto by VRAM (32 on A100, 16 on L4, 8 on T4)")
    p.add_argument("--no-latest", action="store_true", help="Skip saving 5.3GB latest.pt (keeps best.pt)")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    summary = []
    for spec in args.jobs:
        ds, axis, variant = spec.split(":")
        res = run_one_job(
            repo_root=args.repo_root.resolve(),
            results_root=args.results_root.resolve(),
            dataset=ds,
            axis=axis,
            variant=variant,
            seed=args.seed,
            microbatch=args.microbatch,
            save_latest=not args.no_latest,
            smoke=args.smoke,
        )
        if res:
            summary.append((f"{ds}_{axis}_{variant}_s{args.seed}", res))

    print("\n=== ALL REQUESTED ABLATION JOBS COMPLETE ===", flush=True)
    for name, r in summary:
        print(
            f"  {name:24s} | MSE={r['mse']:.4f} | CI={r['ci']:.4f} | rm2={r['rm2']:.4f} | ep={r['epoch']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
