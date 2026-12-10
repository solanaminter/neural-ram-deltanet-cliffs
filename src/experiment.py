"""Complete GPU experiment runner for Neural RAM Limits (Experiments A, B, C, D).

Executes:
  - Exp A: Phase transitions across d in {32, 64, 128}, N=4..160, L=512, 3 seeds,
           comparing Gated DeltaNet, GLA/Mamba SSM, and Softmax KV-Cache.
  - Exp B: End-to-end trained PyTorch sequence models (matched params) across
           d in {32, 64}, 3 seeds, evaluated across N/d register pressure.
  - Exp C: Ablations (forgetting gate alpha, key geometry, program length L, beta).
  - Exp D: Step-by-step exact S_t state-matrix & SVD trajectories for the Three.js Explorer.
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from src.datasets import (
    BYTE_BITS,
    NUM_VALS_LM,
    generate_lm_batch,
    generate_register_program,
)
from src.metrics import (
    compute_burst_stats,
    fit_phase_transition,
    shannon_bits_per_param,
    spectral_diagnostics,
)
from src.models import (
    BytecodeLM,
    GatedDeltaNetRAM,
    GLAMambaRAM,
    NeuralRAMCodebook,
    SoftmaxKVCacheRAM,
)


SEEDS = [42, 137, 2025]


def run_single_ram_trace(
    arch: str,
    d: int,
    num_regs: int,
    length: int,
    seed: int,
    device: torch.device,
    alpha: float | None = None,
    beta: float = 1.0,
    adaptive_gate: bool = False,
    key_geometry: str = "isotropic",
    key_corr: float = 0.25,
) -> Dict[str, Any]:
    """Execute a compiled register-machine bytecode program on an exact Neural RAM engine."""
    prog = generate_register_program(num_regs=num_regs, length=length, seed=seed)
    codebook = NeuralRAMCodebook(
        num_regs=num_regs,
        d=d,
        seed=seed + 10000,
        key_geometry=key_geometry,
        key_corr=key_corr,
        device=device,
    )

    if arch == "deltanet":
        ram = GatedDeltaNetRAM(
            d=d,
            alpha=0.9995 if alpha is None else alpha,
            beta=beta,
            adaptive_gate=adaptive_gate,
            device=device,
        )
    elif arch == "gla":
        ram = GLAMambaRAM(
            d=d,
            alpha=0.995 if alpha is None else alpha,
            beta=beta,
            device=device,
        )
    elif arch == "kvcache":
        ram = SoftmaxKVCacheRAM(d=d, device=device)
    else:
        raise ValueError(f"Unknown arch: {arch}")

    gt_bits_table = codebook.bit_table  # (256, 8)
    prev_bit_errors = torch.zeros(num_regs, BYTE_BITS, dtype=torch.bool, device=device)
    prev_reg_errors = torch.zeros(num_regs, dtype=torch.bool, device=device)

    step_new_bit_flips: List[int] = []
    step_collateral_reg_flips: List[int] = []
    alpha_trace: List[float] = []

    # Measure burst dynamics over the execution phase (after initial LOADs)
    eval_stride = max(1, length // 64)
    for t, st in enumerate(prog.steps):
        if st.did_write:
            k = codebook.keys[st.dst]
            v = codebook.encode_value(st.written_val)
            a_t = ram.write(k, v)
            alpha_trace.append(a_t)

        # Track bit-flip bursts after initialization phase
        if t >= num_regs and (t % eval_stride == 0 or t == length - 1):
            gt_vals = torch.from_numpy(prog.reg_history[t]).long().to(device)
            gt_bits = gt_bits_table[gt_vals].long()  # (N, 8)
            v_hat = ram.read_all(codebook.keys)
            pred_vals, pred_bits = codebook.decode_batch(v_hat)

            cur_bit_err = pred_bits != gt_bits
            cur_reg_err = pred_vals != gt_vals

            newly_flipped_bits = int((cur_bit_err & (~prev_bit_errors)).sum().item())
            # Collateral registers: registers other than st.dst that newly flipped
            col_mask = cur_reg_err & (~prev_reg_errors)
            if st.did_write:
                col_mask[st.dst] = False
            collateral_regs = int(col_mask.sum().item())

            step_new_bit_flips.append(newly_flipped_bits)
            step_collateral_reg_flips.append(collateral_regs)
            prev_bit_errors = cur_bit_err
            prev_reg_errors = cur_reg_err

    # Final full-bank evaluation
    final_gt_vals = torch.from_numpy(prog.reg_history[-1]).long().to(device)
    final_gt_bits = gt_bits_table[final_gt_vals].long()
    final_v_hat = ram.read_all(codebook.keys)
    pred_vals, pred_bits = codebook.decode_batch(final_v_hat)

    exact_recall = float((pred_vals == final_gt_vals).float().mean().item())
    bit_error_rate = float((pred_bits != final_gt_bits).float().mean().item())
    bit_accuracy = 1.0 - bit_error_rate

    # Effective Shannon capacity
    if arch == "kvcache":
        num_state_params = 2 * len(ram.k_cache) * d
    else:
        num_state_params = d * d
    shannon_total_bits, shannon_bpp = shannon_bits_per_param(
        num_regs=num_regs,
        bits_per_reg=BYTE_BITS,
        bit_error_rate=bit_error_rate,
        num_state_params=num_state_params,
    )

    # Multi-hop pointer-chasing evaluation (1, 2, 3 hops) using neural RAM reads!
    pred_vals_cpu = pred_vals.cpu().numpy()
    ptr_acc_by_hop: Dict[int, List[float]] = {1: [], 2: [], 3: []}
    for start_reg, hops, target_val in prog.pointer_queries:
        cur = start_reg
        for _ in range(hops):
            cur = int(pred_vals_cpu[cur]) % num_regs
        predicted_target = int(pred_vals_cpu[cur])
        ptr_acc_by_hop[hops].append(1.0 if predicted_target == target_val else 0.0)

    # Spectral diagnostics (for matrix-state models)
    if arch in ("deltanet", "gla"):
        spec = spectral_diagnostics(ram.S)
    else:
        spec = {
            "singular_values": [],
            "sigma_max": 0.0,
            "sigma_min": 0.0,
            "sigma_median": 0.0,
            "frobenius_norm": 0.0,
            "effective_rank": float(min(len(ram.k_cache), d)),
            "normalized_eff_rank": 1.0,
            "spectral_entropy_bits": float(np.log2(d)),
            "condition_ratio_85": 1.0,
        }

    burst = compute_burst_stats(step_new_bit_flips, step_collateral_reg_flips)

    return {
        "arch": arch,
        "d": d,
        "num_regs": num_regs,
        "rho": round(num_regs / float(d), 4),
        "length": length,
        "seed": seed,
        "exact_recall": round(exact_recall, 5),
        "bit_accuracy": round(bit_accuracy, 5),
        "bit_error_rate": round(bit_error_rate, 5),
        "shannon_total_bits": round(shannon_total_bits, 3),
        "shannon_bits_per_param": round(shannon_bpp, 6),
        "ptr_hop1_acc": round(float(np.mean(ptr_acc_by_hop[1])), 5),
        "ptr_hop2_acc": round(float(np.mean(ptr_acc_by_hop[2])), 5),
        "ptr_hop3_acc": round(float(np.mean(ptr_acc_by_hop[3])), 5),
        "alpha_mean": round(float(np.mean(alpha_trace)) if alpha_trace else 1.0, 6),
        "effective_rank": round(spec["effective_rank"], 4),
        "normalized_eff_rank": round(spec["normalized_eff_rank"], 5),
        "spectral_entropy_bits": round(spec["spectral_entropy_bits"], 4),
        "frobenius_norm": round(spec["frobenius_norm"], 4),
        "sigma_max": round(spec["sigma_max"], 4),
        "condition_ratio_85": round(spec["condition_ratio_85"], 4),
        "singular_values": spec["singular_values"],
        **burst,
    }


def run_experiment_a(device: torch.device, out_dir: Path) -> Dict[str, Any]:
    """Experiment A: Phase transition curves across d in {32, 64, 128}, N=4..160, L=512."""
    print("[Exp A] Running phase transition sweep across d={32, 64, 128}, 3 seeds...")
    t0 = time.time()

    rho_grid = [
        0.125, 0.25, 0.375, 0.50, 0.5625, 0.625, 0.6875,
        0.75, 0.8125, 0.875, 0.9375, 1.00, 1.125, 1.25,
    ]
    dims = [32, 64, 128]
    archs = ["deltanet", "gla", "kvcache"]
    length = 512

    records: List[Dict[str, Any]] = []
    for d in dims:
        for rho in rho_grid:
            num_regs = max(4, min(160, int(round(rho * d))))
            for arch in archs:
                for seed in SEEDS:
                    rec = run_single_ram_trace(
                        arch=arch,
                        d=d,
                        num_regs=num_regs,
                        length=length,
                        seed=seed,
                        device=device,
                    )
                    records.append(rec)

    # Aggregate mean/std across seeds and fit phase-transition cliffs
    summary: List[Dict[str, Any]] = []
    fits: Dict[str, Dict[str, Any]] = {}

    for d in dims:
        for arch in archs:
            sub_arch = [r for r in records if r["d"] == d and r["arch"] == arch]
            unique_rhos = sorted(set(r["rho"] for r in sub_arch))
            fit_rhos, fit_recalls = [], []
            for rho in unique_rhos:
                pts = [r for r in sub_arch if r["rho"] == rho]
                recalls = [p["exact_recall"] for p in pts]
                bers = [p["bit_error_rate"] for p in pts]
                bpps = [p["shannon_bits_per_param"] for p in pts]
                eranks = [p["normalized_eff_rank"] for p in pts]
                sent = [p["spectral_entropy_bits"] for p in pts]
                bursts = [p["mean_burst_bits"] for p in pts]
                collat = [p["mean_collateral_regs_per_write"] for p in pts]
                h1 = [p["ptr_hop1_acc"] for p in pts]
                h2 = [p["ptr_hop2_acc"] for p in pts]
                h3 = [p["ptr_hop3_acc"] for p in pts]

                fit_rhos.append(rho)
                fit_recalls.append(float(np.mean(recalls)))

                summary.append({
                    "arch": arch,
                    "d": d,
                    "num_regs": pts[0]["num_regs"],
                    "rho": rho,
                    "recall_mean": round(float(np.mean(recalls)), 5),
                    "recall_std": round(float(np.std(recalls, ddof=1)), 5),
                    "ber_mean": round(float(np.mean(bers)), 5),
                    "ber_std": round(float(np.std(bers, ddof=1)), 5),
                    "shannon_bpp_mean": round(float(np.mean(bpps)), 6),
                    "shannon_bpp_std": round(float(np.std(bpps, ddof=1)), 6),
                    "shannon_total_bits_mean": round(float(np.mean([p["shannon_total_bits"] for p in pts])), 3),
                    "norm_eff_rank_mean": round(float(np.mean(eranks)), 5),
                    "spec_entropy_mean": round(float(np.mean(sent)), 4),
                    "mean_burst_bits": round(float(np.mean(bursts)), 3),
                    "max_burst_bits": int(np.max([p["max_burst_bits"] for p in pts])),
                    "collateral_regs_mean": round(float(np.mean(collat)), 4),
                    "ptr_hop1_mean": round(float(np.mean(h1)), 5),
                    "ptr_hop2_mean": round(float(np.mean(h2)), 5),
                    "ptr_hop3_mean": round(float(np.mean(h3)), 5),
                    "svd_mean": (
                        [round(float(x), 5) for x in np.mean([p["singular_values"] for p in pts], axis=0)]
                        if pts[0]["singular_values"] else []
                    ),
                })

            fits[f"{arch}_d{d}"] = fit_phase_transition(fit_rhos, fit_recalls)

    payload = {
        "experiment": "exp_a_phase_transition",
        "dims": dims,
        "length": length,
        "seeds": SEEDS,
        "runtime_sec": round(time.time() - t0, 2),
        "phase_fits": fits,
        "summary": summary,
    }

    with open(out_dir / "exp_a_phase_transition.json", "w") as f:
        json.dump(payload, f, indent=2)

    # Save flat CSV (without nested svd_mean array)
    csv_fields = [k for k in summary[0].keys() if k != "svd_mean"]
    with open(out_dir / "exp_a_phase_transition.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for row in summary:
            w.writerow({k: row[k] for k in csv_fields})

    print(f"[Exp A] Done in {payload['runtime_sec']}s. Fits: {json.dumps(fits)}")
    return payload


def run_experiment_b(device: torch.device, out_dir: Path) -> Dict[str, Any]:
    """Experiment B: End-to-end trained PyTorch sequence models (matched params)."""
    print("[Exp B] Training end-to-end Gated DeltaNet, GLA/Mamba, Softmax KV-Cache LMs...")
    t0 = time.time()

    dims = [32, 64]
    archs = ["deltanet", "gla", "kvcache"]
    train_steps = 400
    batch_size = 64
    eval_rhos = [0.25, 0.375, 0.50, 0.625, 0.75, 0.875, 1.00, 1.25]

    raw_rows: List[Dict[str, Any]] = []
    param_counts: Dict[str, int] = {}

    for d in dims:
        for arch in archs:
            for seed in SEEDS:
                torch.manual_seed(seed)
                np.random.seed(seed)
                rng = np.random.default_rng(seed)

                # Single head with d_head = d so state matrix is exactly d x d!
                model = BytecodeLM(
                    arch=arch,
                    d_model=d,
                    num_heads=1,
                    num_layers=2,
                    max_seq_len=512,
                ).to(device)
                param_counts[f"{arch}_d{d}"] = model.count_params()

                opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-2)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps)
                t_m = time.time()

                model.train()
                # Curriculum over register counts N in [4, int(1.1*d)]
                min_n = max(4, d // 8)
                max_n = int(round(1.1 * d))
                for step in range(train_steps):
                    n_regs = int(rng.integers(min_n, max_n + 1))
                    n_writes = int(round(n_regs * 1.4))
                    op_ids, reg_ids, val_ids, targets, qmask = generate_lm_batch(
                        batch_size=batch_size,
                        num_regs=n_regs,
                        num_writes=n_writes,
                        num_queries=min(16, n_regs),
                        rng=rng,
                        device=device,
                    )
                    logits, _ = model(op_ids, reg_ids, val_ids)
                    q_logits = logits[qmask]
                    q_targets = targets[qmask]
                    loss = F.cross_entropy(q_logits, q_targets)

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()

                # Evaluate across register pressure rho = N/d on held-out programs
                model.eval()
                eval_rng = np.random.default_rng(seed + 99999)
                with torch.no_grad():
                    for rho in eval_rhos:
                        n_regs = max(4, int(round(rho * d)))
                        n_writes = int(round(n_regs * 1.5))
                        correct = 0
                        total = 0
                        alpha_means = []
                        eff_ranks = []

                        for _ in range(4):  # 4 x 32 = 128 held-out programs per point
                            op_ids, reg_ids, val_ids, targets, qmask = generate_lm_batch(
                                batch_size=32,
                                num_regs=n_regs,
                                num_writes=n_writes,
                                num_queries=min(24, n_regs),
                                rng=eval_rng,
                                device=device,
                            )
                            logits, diags = model(op_ids, reg_ids, val_ids, return_diagnostics=True)
                            preds = logits[qmask].argmax(dim=-1)
                            targs = targets[qmask]
                            correct += int((preds == targs).sum().item())
                            total += int(targs.numel())

                            if diags:
                                last_diag = diags[-1]
                                alpha_means.append(float(last_diag["alpha_mean"].item()))
                                if "final_S" in last_diag:
                                    # Average effective rank across first 8 items in batch
                                    S_sub = last_diag["final_S"][:8, 0]  # (8, d, d)
                                    for b_i in range(S_sub.shape[0]):
                                        eff_ranks.append(
                                            spectral_diagnostics(S_sub[b_i])["normalized_eff_rank"]
                                        )

                        acc = correct / float(max(1, total))
                        raw_rows.append({
                            "arch": arch,
                            "d": d,
                            "num_regs": n_regs,
                            "rho": rho,
                            "seed": seed,
                            "eval_accuracy": round(acc, 5),
                            "alpha_mean": round(float(np.mean(alpha_means)) if alpha_means else 1.0, 5),
                            "norm_eff_rank": round(float(np.mean(eff_ranks)) if eff_ranks else 1.0, 5),
                        })
                print(f"  [Exp B] finished {arch} d={d} seed={seed} in {time.time()-t_m:.1f}s (acc@0.25={raw_rows[-len(eval_rhos)]['eval_accuracy']:.3f}, acc@1.00={raw_rows[-2]['eval_accuracy']:.3f})", flush=True)

    # Summarize across seeds
    summary: List[Dict[str, Any]] = []
    for d in dims:
        for arch in archs:
            for rho in eval_rhos:
                pts = [r for r in raw_rows if r["d"] == d and r["arch"] == arch and r["rho"] == rho]
                accs = [p["eval_accuracy"] for p in pts]
                summary.append({
                    "arch": arch,
                    "d": d,
                    "num_regs": pts[0]["num_regs"],
                    "rho": rho,
                    "accuracy_mean": round(float(np.mean(accs)), 5),
                    "accuracy_std": round(float(np.std(accs, ddof=1)), 5),
                    "alpha_mean": round(float(np.mean([p["alpha_mean"] for p in pts])), 5),
                    "norm_eff_rank_mean": round(float(np.mean([p["norm_eff_rank"] for p in pts])), 5),
                    "param_count": param_counts[f"{arch}_d{d}"],
                })

    payload = {
        "experiment": "exp_b_trained_models",
        "dims": dims,
        "train_steps": train_steps,
        "seeds": SEEDS,
        "param_counts": param_counts,
        "runtime_sec": round(time.time() - t0, 2),
        "summary": summary,
    }
    with open(out_dir / "exp_b_trained_models.json", "w") as f:
        json.dump(payload, f, indent=2)

    with open(out_dir / "exp_b_trained_models.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print(f"[Exp B] Done in {payload['runtime_sec']}s. Params: {param_counts}")
    return payload


def run_experiment_c(device: torch.device, out_dir: Path) -> Dict[str, Any]:
    """Experiment C: Ablation suite at d=64, 3 seeds."""
    print("[Exp C] Running ablations (forgetting gate, key geometry, program length, beta)...")
    t0 = time.time()
    d = 64

    # 1. Forgetting gate alpha ablation across rho
    alpha_ablation: List[Dict[str, Any]] = []
    alpha_configs = [
        ("alpha=1.000", 1.0, False),
        ("alpha=0.999", 0.999, False),
        ("alpha=0.995", 0.995, False),
        ("alpha=0.990", 0.990, False),
        ("alpha=0.980", 0.980, False),
        ("alpha=0.950", 0.950, False),
        ("adaptive", 0.998, True),
    ]
    for label, a_val, is_adapt in alpha_configs:
        for rho in [0.25, 0.50, 0.625, 0.75, 0.875, 1.00]:
            n_regs = int(round(rho * d))
            pts = [
                run_single_ram_trace(
                    arch="deltanet", d=d, num_regs=n_regs, length=512,
                    seed=s, device=device, alpha=a_val, adaptive_gate=is_adapt,
                )
                for s in SEEDS
            ]
            alpha_ablation.append({
                "config": label,
                "alpha": a_val,
                "rho": rho,
                "recall_mean": round(float(np.mean([p["exact_recall"] for p in pts])), 5),
                "recall_std": round(float(np.std([p["exact_recall"] for p in pts], ddof=1)), 5),
                "shannon_bpp_mean": round(float(np.mean([p["shannon_bits_per_param"] for p in pts])), 6),
                "effective_alpha": round(float(np.mean([p["alpha_mean"] for p in pts])), 6),
            })

    # 2. Key geometry ablation (orthonormal vs isotropic vs correlated)
    key_ablation: List[Dict[str, Any]] = []
    for geom in ["orthonormal", "isotropic", "correlated"]:
        for rho in [0.25, 0.50, 0.625, 0.75, 0.875, 1.00, 1.125, 1.25]:
            n_regs = int(round(rho * d))
            pts = [
                run_single_ram_trace(
                    arch="deltanet", d=d, num_regs=n_regs, length=512,
                    seed=s, device=device, key_geometry=geom, key_corr=0.25,
                )
                for s in SEEDS
            ]
            key_ablation.append({
                "key_geometry": geom,
                "rho": rho,
                "recall_mean": round(float(np.mean([p["exact_recall"] for p in pts])), 5),
                "recall_std": round(float(np.std([p["exact_recall"] for p in pts], ddof=1)), 5),
                "ber_mean": round(float(np.mean([p["bit_error_rate"] for p in pts])), 5),
                "frobenius_norm": round(float(np.mean([p["frobenius_norm"] for p in pts])), 4),
            })

    # 3. Program length / overwrite scaling at rho=0.625 (N=40, d=64)
    length_ablation: List[Dict[str, Any]] = []
    for length in [64, 128, 256, 512]:
        for arch in ["deltanet", "gla", "kvcache"]:
            pts = [
                run_single_ram_trace(
                    arch=arch, d=d, num_regs=40, length=length,
                    seed=s, device=device,
                )
                for s in SEEDS
            ]
            length_ablation.append({
                "arch": arch,
                "length": length,
                "rho": 0.625,
                "recall_mean": round(float(np.mean([p["exact_recall"] for p in pts])), 5),
                "recall_std": round(float(np.std([p["exact_recall"] for p in pts], ddof=1)), 5),
                "ber_mean": round(float(np.mean([p["bit_error_rate"] for p in pts])), 5),
            })

    # 4. Write step-size beta ablation at rho=0.75 (N=48, d=64)
    beta_ablation: List[Dict[str, Any]] = []
    for beta in [0.5, 0.75, 1.0, 1.25, 1.5]:
        pts = [
            run_single_ram_trace(
                arch="deltanet", d=d, num_regs=48, length=512,
                seed=s, device=device, beta=beta,
            )
            for s in SEEDS
        ]
        beta_ablation.append({
            "beta": beta,
            "rho": 0.75,
            "recall_mean": round(float(np.mean([p["exact_recall"] for p in pts])), 5),
            "recall_std": round(float(np.std([p["exact_recall"] for p in pts], ddof=1)), 5),
            "frobenius_norm": round(float(np.mean([p["frobenius_norm"] for p in pts])), 4),
        })

    payload = {
        "experiment": "exp_c_ablations",
        "d": d,
        "seeds": SEEDS,
        "runtime_sec": round(time.time() - t0, 2),
        "alpha_ablation": alpha_ablation,
        "key_ablation": key_ablation,
        "length_ablation": length_ablation,
        "beta_ablation": beta_ablation,
    }
    with open(out_dir / "exp_c_ablations.json", "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[Exp C] Done in {payload['runtime_sec']}s.")
    return payload


def run_experiment_d_3d_trajectory(device: torch.device, out_dir: Path) -> Dict[str, Any]:
    """Experiment D: Step-by-step exact S_t state-matrix & SVD trajectories for Three.js Explorer."""
    print("[Exp D] Recording real step-by-step 3D S_t trajectories for Three.js Explorer...")
    t0 = time.time()
    d = 32
    length = 64
    seed = 42

    regimes = [
        {"id": "safe", "label": "Safe Regime (N=12, N/d=0.375)", "num_regs": 12},
        {"id": "pre_cliff", "label": "Pre-Cliff (N=20, N/d=0.625)", "num_regs": 20},
        {"id": "critical", "label": "Critical Cliff (N=26, N/d=0.813)", "num_regs": 26},
        {"id": "collapse", "label": "Bit-Flip Collapse (N=36, N/d=1.125)", "num_regs": 36},
    ]

    exported_regimes: Dict[str, Any] = {}
    for reg in regimes:
        n_regs = reg["num_regs"]
        prog = generate_register_program(num_regs=n_regs, length=length, seed=seed)
        codebook = NeuralRAMCodebook(num_regs=n_regs, d=d, seed=seed + 10000, device=device)

        dn = GatedDeltaNetRAM(d=d, alpha=0.9995, beta=1.0, device=device)
        gla = GLAMambaRAM(d=d, alpha=0.995, beta=1.0, device=device)
        kv = SoftmaxKVCacheRAM(d=d, device=device)

        prev_bit_err = torch.zeros(n_regs, BYTE_BITS, dtype=torch.bool, device=device)
        prev_reg_err = torch.zeros(n_regs, dtype=torch.bool, device=device)
        frames: List[Dict[str, Any]] = []

        for t, st in enumerate(prog.steps):
            a_t = 1.0
            if st.did_write:
                k = codebook.keys[st.dst]
                v = codebook.encode_value(st.written_val)
                a_t = dn.write(k, v)
                gla.write(k, v)
                kv.write(k, v)

            live_mask = prog.live_mask_history[t]
            live_idx = np.where(live_mask)[0]
            gt_vals = torch.from_numpy(prog.reg_history[t]).long().to(device)
            gt_bits = codebook.bit_table[gt_vals].long()

            dn_pvals, dn_pbits = codebook.decode_batch(dn.read_all(codebook.keys))
            gla_pvals, _ = codebook.decode_batch(gla.read_all(codebook.keys))
            kv_pvals, _ = codebook.decode_batch(kv.read_all(codebook.keys))

            live_t = torch.from_numpy(live_idx).long().to(device)
            dn_recall = float((dn_pvals[live_t] == gt_vals[live_t]).float().mean().item())
            gla_recall = float((gla_pvals[live_t] == gt_vals[live_t]).float().mean().item())
            kv_recall = float((kv_pvals[live_t] == gt_vals[live_t]).float().mean().item())

            cur_bit_err = dn_pbits != gt_bits
            cur_reg_err = dn_pvals != gt_vals
            ber = float(cur_bit_err[live_t].float().mean().item())
            new_flips = int((cur_bit_err[live_t] & (~prev_bit_err[live_t])).sum().item())

            col_mask = cur_reg_err & (~prev_reg_err)
            if st.did_write:
                col_mask[st.dst] = False
            col_flips = int(col_mask[live_t].sum().item())

            prev_bit_err = cur_bit_err
            prev_reg_err = cur_reg_err

            # Downsample 32x32 -> 16x16 block-max-abs-signed grid for sleek 60fps JSON + full 32 SVD
            S_np = dn.S.detach().cpu().numpy()
            S_16 = S_np.reshape(16, 2, 16, 2).mean(axis=(1, 3))
            S_quant = [[round(float(x), 3) for x in row] for row in S_16]

            spec = spectral_diagnostics(dn.S)
            reg_bit_errors = [
                int(cur_bit_err[r].sum().item()) if live_mask[r] else -1
                for r in range(n_regs)
            ]

            frames.append({
                "step": t,
                "opcode": st.opcode,
                "dst": st.dst,
                "did_write": st.did_write,
                "assembly": st.assembly,
                "live_regs": int(len(live_idx)),
                "deltanet_recall": round(dn_recall, 4),
                "gla_recall": round(gla_recall, 4),
                "kvcache_recall": round(kv_recall, 4),
                "bit_error_rate": round(ber, 4),
                "new_bit_flips": new_flips,
                "collateral_reg_flips": col_flips,
                "alpha_t": round(a_t, 5),
                "eff_rank": round(spec["effective_rank"], 3),
                "frobenius_norm": round(spec["frobenius_norm"], 3),
                "svd": [round(float(x), 3) for x in spec["singular_values"]],
                "S_grid": S_quant,
                "reg_bit_errors": reg_bit_errors,
            })

        exported_regimes[reg["id"]] = {
            "id": reg["id"],
            "label": reg["label"],
            "d": d,
            "num_regs": n_regs,
            "rho": round(n_regs / float(d), 4),
            "length": length,
            "frames": frames,
        }

    payload = {
        "experiment": "exp_d_3d_trajectory",
        "d": d,
        "grid_size": 16,
        "length": length,
        "runtime_sec": round(time.time() - t0, 2),
        "regimes": exported_regimes,
    }
    with open(out_dir / "exp_d_3d_trajectory.json", "w") as f:
        json.dump(payload, f)  # compact JSON for fast web loading

    print(f"[Exp D] Done in {payload['runtime_sec']}s.")
    return payload


def run_all_experiments(out_dir: str = "results") -> Dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Neural RAM Limits suite on device={device} (CUDA={torch.cuda.is_available()})")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    res_a = run_experiment_a(device, out_path)
    res_b = run_experiment_b(device, out_path)
    res_c = run_experiment_c(device, out_path)
    res_d = run_experiment_d_3d_trajectory(device, out_path)

    manifest = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "exp_a_runtime_sec": res_a["runtime_sec"],
        "exp_b_runtime_sec": res_b["runtime_sec"],
        "exp_c_runtime_sec": res_c["runtime_sec"],
        "exp_d_runtime_sec": res_d["runtime_sec"],
        "phase_fits": res_a["phase_fits"],
    }
    with open(out_path / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


if __name__ == "__main__":
    run_all_experiments("results")
