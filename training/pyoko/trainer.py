"""Training loop, bucketed batching, validation metrics, and artifact export."""

import concurrent.futures
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torchaudio
from scipy.special import expit
from scipy.stats import pearsonr
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from pyoko.audio import BANDS, FEATURES, SCALAR_START, SCALARS, RustFrontend
from pyoko.augment import augment_batch, dct_matrix, vtlp_constants
from pyoko.datasets import SEED
from pyoko.model import (
    LOOKAHEAD,
    MODEL_FORMAT_VERSION,
    OUTPUTS,
    TCN_BLOCKS,
    TCN_CHANNELS,
    TCN_DILATIONS,
    TCN_KERNEL,
    WEIGHT_GROUP_SIZE,
    CausalTcn,
    load_pyk,
    pack_pyk,
)
from pyoko.recipes import RecipeSpec

BUCKET_LENGTHS = (192, 288, 384, 512, 768, 1024, 1536, 2400)


def unpack_utterances(data, corpus_weight=1.0, vowel_scales=None, compact=False):
    """Split flattened cached corpus arrays into per-utterance sequences with weights applied."""
    x = data["x"]
    y = data["vowel"]
    soft = data["soft"]
    conf = data["confidence"].copy() * corpus_weight
    if vowel_scales:
        for vowel_idx, scale in vowel_scales.items():
            conf[y == vowel_idx] *= scale
    ctrl = data["controls"]
    cmask = data["closure_mask"]
    lengths = data["lengths"]

    if compact:
        ms_all = np.empty((len(x), BANDS + SCALARS), dtype=np.float32)
        ms_all[:, :BANDS] = x[:, :BANDS]
        ms_all[:, BANDS:] = x[:, SCALAR_START:]
        y_all = y.astype(np.int8)
        tgt_all = np.empty((len(x), 12), dtype=np.float32)
        tgt_all[:, :5] = soft
        tgt_all[:, 5] = conf
        tgt_all[:, 6:10] = ctrl
        tgt_all[:, 10] = cmask
        tgt_all[:, 11] = 1.0
        utterances = []
        cursor = 0
        for n in lengths:
            n = int(n)
            sl = slice(cursor, cursor + n)
            utterances.append((ms_all[sl], y_all[sl], tgt_all[sl]))
            cursor += n
        return utterances

    utterances = []
    cursor = 0
    for n in lengths:
        n = int(n)
        sl = slice(cursor, cursor + n)
        utterances.append((x[sl], y[sl], soft[sl], conf[sl], ctrl[sl], cmask[sl]))
        cursor += n
    return utterances


def build_length_buckets(utterances, batch_size=64, rng=None, fixed_buckets=False):
    """Build lightweight (max_len, utterance_indices, pad_batch) specs for on-demand packing."""
    if fixed_buckets:
        grouped = {bucket: [] for bucket in BUCKET_LENGTHS}
        for ui, u in enumerate(utterances):
            n = len(u[0])
            bucket = next((b for b in BUCKET_LENGTHS if b >= n), ((n + 127) // 128) * 128)
            grouped.setdefault(bucket, []).append(ui)
        specs = []
        for bucket, indices in grouped.items():
            if not indices:
                continue
            perm = rng.permutation(indices) if rng is not None else np.array(indices)
            for start in range(0, len(perm), batch_size):
                specs.append((bucket, perm[start : start + batch_size], batch_size))
        return specs

    order = np.argsort([len(u[0]) for u in utterances])
    return [
        (
            max(len(utterances[int(i)][0]) for i in order[start : start + batch_size]),
            order[start : start + batch_size],
            None,
        )
        for start in range(0, len(order), batch_size)
    ]


def _alloc_train_buffers(batch_size, max_seq, pinned=False):
    return (
        torch.empty((batch_size, max_seq, BANDS + SCALARS), dtype=torch.float32, pin_memory=pinned),
        torch.empty((batch_size, max_seq - LOOKAHEAD), dtype=torch.int8, pin_memory=pinned),
        torch.empty((batch_size, max_seq - LOOKAHEAD, 12), dtype=torch.float32, pin_memory=pinned),
    )


def _pack_train_cpu(buf, utterances, idxs, max_n, pad_batch=None):
    b = pad_batch if pad_batch is not None else len(idxs)
    ms = buf[0][:b, : max_n + LOOKAHEAD]
    y = buf[1][:b, :max_n]
    tgt = buf[2][:b, :max_n]
    ms_np, y_np, tgt_np = ms.numpy(), y.numpy(), tgt.numpy()
    ms_np.fill(0.0)
    y_np.fill(-1)
    tgt_np.fill(0.0)
    for row_i, ui in enumerate(idxs):
        ums, uy, utgt = utterances[int(ui)]
        n = len(ums)
        ms_np[row_i, :n] = ums
        if LOOKAHEAD > 0:
            ms_np[row_i, n : n + LOOKAHEAD] = ums[-1]
        y_np[row_i, :n] = uy
        tgt_np[row_i, :n] = utgt
    return ms, y, tgt


def _pack_eval_batch(utterances, idxs, max_n):
    b = len(idxs)
    bx = np.zeros((b, max_n + LOOKAHEAD, FEATURES), dtype=np.float32)
    by = np.full((b, max_n), -1, dtype=np.int64)
    bctrl = np.zeros((b, max_n, 4), dtype=np.float32)
    bvalid = np.zeros((b, max_n), dtype=np.float32)
    for row_i, ui in enumerate(idxs):
        ux, uy, _, _, uctrl, _ = utterances[int(ui)]
        n = len(ux)
        bx[row_i, :n] = ux
        if LOOKAHEAD > 0:
            bx[row_i, n : n + LOOKAHEAD] = ux[-1]
        by[row_i, :n] = uy
        bctrl[row_i, :n] = uctrl
        bvalid[row_i, :n] = 1.0
    return bx, by, bctrl, bvalid


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) <= 1e-8 or np.std(b) <= 1e-8:
        return 0.0
    return float(pearsonr(a, b).statistic)


def compute_validation_metrics(
    pred: np.ndarray,
    y_validation: np.ndarray,
    ctrl_val: np.ndarray,
    lvl_val: np.ndarray,
    dsp_pred: np.ndarray | None = None,
    val_uts_count: int = 0,
    train_uts_count: int = 0,
) -> dict:
    """Compute per-corpus validation metrics, guarding corpora without vowel targets."""
    selected = y_validation >= 0
    if selected.any():
        actual = y_validation[selected]
        predicted = pred[selected, :5].argmax(axis=1)
        matrix = np.bincount(actual * 5 + predicted, minlength=25).reshape(5, 5)
        tp_v = np.diag(matrix).astype(np.float64)
        fp_v = matrix.sum(axis=0) - tp_v
        fn_v = matrix.sum(axis=1) - tp_v
        support_v = matrix.sum(axis=1) > 0
        denom_v = 2.0 * tp_v + fp_v + fn_v
        per_vowel_f1 = np.where(denom_v > 0.0, (2.0 * tp_v) / np.maximum(1.0, denom_v), 0.0)
        macro_vowel_f1 = float(per_vowel_f1[support_v].mean()) if support_v.any() else None
        accuracy = float((actual == predicted).mean())
        dsp_acc = float((actual == dsp_pred).mean()) if dsp_pred is not None else None
        majority_acc = float(np.bincount(actual).max() / len(actual))
        confusion = matrix.tolist()
    else:
        macro_vowel_f1 = None
        accuracy = None
        dsp_acc = None
        majority_acc = None
        confusion = [[0] * 5 for _ in range(5)]

    cl_prob = expit(pred[:, 5])
    cl_true = ctrl_val[:, 0] > 0.8
    cl_pred = (cl_prob > 0.5) & (lvl_val > 0.12)
    tp = int((cl_true & cl_pred).sum())
    fp = int((~cl_true & cl_pred).sum())
    fn = int((cl_true & ~cl_pred).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    best_f1, best_th = f1, 0.5
    for cand_th in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
        c_pred = (cl_prob > cand_th) & (lvl_val > 0.12)
        c_tp = int((cl_true & c_pred).sum())
        c_fp = int((~cl_true & c_pred).sum())
        c_fn = int((cl_true & ~c_pred).sum())
        c_f1 = 2 * c_tp / max(1, 2 * c_tp + c_fp + c_fn)
        if c_f1 > best_f1:
            best_f1, best_th = c_f1, cand_th

    vo_prob = expit(pred[:, 6])
    vo_true = ctrl_val[:, 1] > 0.5
    vo_pred = vo_prob > 0.5
    vo_acc = float((vo_pred == vo_true).mean())
    non_voice = ~vo_true
    false_voice_rate = float(vo_pred[non_voice].mean()) if non_voice.any() else None
    voiced_vowels = selected & vo_true
    voiced_vowel_recall = float(vo_pred[voiced_vowels].mean()) if voiced_vowels.any() else None
    acc_prob = expit(pred[:, 7])
    br_prob = expit(pred[:, 8])
    return {
        "training_utterances": int(train_uts_count),
        "validation_utterances": int(val_uts_count),
        "vowel_frames": int(selected.sum()),
        "accuracy": accuracy,
        "macro_vowel_f1": macro_vowel_f1,
        "dsp_baseline_accuracy": dsp_acc,
        "majority_class_accuracy": majority_acc,
        "confusion_aiueo": confusion,
        "closure_precision": float(prec),
        "closure_recall": float(rec),
        "closure_f1": float(f1),
        "closure_best_threshold": float(best_th),
        "closure_best_f1": float(best_f1),
        "voice_accuracy": vo_acc,
        "false_voice_rate": false_voice_rate,
        "voiced_vowel_recall": voiced_vowel_recall,
        "accent_corr": pearson(acc_prob, ctrl_val[:, 2]),
        "breath_corr": pearson(br_prob, ctrl_val[:, 3]),
    }


def run_training(
    recipe: RecipeSpec,
    output: Path,
    cache_dir: Path,
    epochs: int,
    batch_size: int | None,
    no_bf16: bool,
    eval_only: bool,
    device,
    rust: RustFrontend,
) -> dict:
    """Train or evaluate CausalTcn for recipe and write weights, metrics, card, and licenses."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    train_corpora = recipe.train_corpora
    eval_corpora = recipe.eval_corpora
    weights_path = output / recipe.weights_filename

    train_meta: dict[str, dict[str, int]] = {}
    if eval_only:
        for corpus in train_corpora:
            p = cache_dir / f"{corpus.name}-train.npz"
            if p.is_file():
                with np.load(p) as data:
                    train_meta[corpus.name] = {"utterances": int(data["utterances"])}
        network = load_pyk(weights_path, device="cpu")
        payload = pack_pyk(network)
        rust.verify_weights(payload)
        network = network.to(device)
    else:
        utterances = []

        def _load_corpus(corpus):
            with np.load(cache_dir / f"{corpus.name}-train.npz") as data:
                uts = unpack_utterances(
                    data,
                    corpus_weight=corpus.weight,
                    vowel_scales=corpus.vowel_scales or None,
                    compact=True,
                )
                valid = int((data["vowel"] >= 0).sum())
                frames = len(data["vowel"])
                meta = {"utterances": int(data["utterances"])}
            return corpus.name, meta, uts, frames, valid

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, min(4, len(train_corpora)))
        ) as load_pool:
            for name, meta, uts, frames, valid in load_pool.map(_load_corpus, train_corpora):
                train_meta[name] = meta
                utterances.extend(uts)
                mass = sum(float(u[2][:, 5].sum()) for u in uts)
                print(
                    f"Corpus {name:14s}: utts={len(uts):5d}, frames={frames:7d}, valid={valid:7d}, mass={mass:10.1f}",
                    flush=True,
                )

        pos_cl = sum(float(((u[2][:, 6] > 0.8) * u[2][:, 10]).sum()) for u in utterances)
        neg_cl = sum(float(((u[2][:, 6] <= 0.8) * u[2][:, 10]).sum()) for u in utterances)
        cl_pos_weight = torch.tensor(
            [min(2.8, max(1.7, neg_cl / max(1.0, pos_cl) * 0.050))], device=device
        )

        pos_vo = sum(float((u[2][:, 7] > 0.5).sum()) for u in utterances)
        neg_vo = sum(float((u[2][:, 7] <= 0.5).sum()) for u in utterances)
        voice_pos_weight = torch.tensor(
            [min(4.0, max(0.90, neg_vo / max(1.0, pos_vo)))], device=device
        )

        effective_batch = batch_size or (96 if device.type != "cpu" else 32)
        use_fixed = device.type == "xpu"
        use_amp = (not no_bf16) and (device.type in ("xpu", "cuda"))
        batch_specs = build_length_buckets(
            utterances, batch_size=effective_batch, rng=rng, fixed_buckets=use_fixed
        )
        max_seq = max(max_n + LOOKAHEAD for max_n, _, _ in batch_specs)

        network = CausalTcn().to(device)
        lr = (0.0025 if effective_batch >= 96 else 0.0022) if device.type != "cpu" else 0.0018
        optimizer = torch.optim.AdamW(network.parameters(), lr=lr, weight_decay=1.2e-3)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00008)

        dct_t = torch.from_numpy(dct_matrix().T).to(device)
        mel_ramp = torch.linspace(-1.0, 1.0, BANDS, device=device).view(1, 1, BANDS)
        vtlp_hz, vtlp_c0, vtlp_step, low_taper = vtlp_constants(device)
        band_idx = torch.arange(BANDS, device=device).view(1, 1, BANDS)
        time_idx = torch.arange(max_seq, device=device).view(1, max_seq, 1)
        ema_start = max(0, epochs - 20)
        qat_start = ema_start
        ema_model = None
        pinned = device.type in ("xpu", "cuda")
        bufs = [
            _alloc_train_buffers(effective_batch, max_seq, pinned=pinned),
            _alloc_train_buffers(effective_batch, max_seq, pinned=pinned),
        ]
        event_mod = getattr(torch, device.type, None)
        event_cls = getattr(event_mod, "Event", None) if event_mod is not None else None
        buf_events = [None, None]
        non_blocking = pinned

        def _pack_slot(slot, idxs, max_n, pad_b):
            if buf_events[slot] is not None:
                buf_events[slot].synchronize()
            return _pack_train_cpu(bufs[slot], utterances, idxs, max_n, pad_batch=pad_b)

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pack_pool:
            for epoch in range(epochs):
                network.qat = epoch >= qat_start
                network.train()
                running = torch.zeros((), device=device)
                total_frames = torch.zeros((), device=device)
                epoch_specs = build_length_buckets(
                    utterances, batch_size=effective_batch, rng=rng, fixed_buckets=use_fixed
                )
                order = rng.permutation(len(epoch_specs))
                first_max, first_idxs, first_pad = epoch_specs[int(order[0])]
                fut = pack_pool.submit(_pack_slot, 0, first_idxs, first_max, first_pad)
                for k in range(len(order)):
                    slot = k & 1
                    ms_cpu, y_cpu, tgt_cpu = fut.result()
                    ms_dev = ms_cpu.to(device, non_blocking=non_blocking)
                    y_dev = y_cpu.to(device, non_blocking=non_blocking)
                    tgt_dev = tgt_cpu.to(device, non_blocking=non_blocking)
                    if event_cls is not None:
                        ev = event_cls()
                        ev.record()
                        buf_events[slot] = ev
                    if k + 1 < len(order):
                        nxt_max, nxt_idxs, nxt_pad = epoch_specs[int(order[k + 1])]
                        fut = pack_pool.submit(_pack_slot, (k + 1) & 1, nxt_idxs, nxt_max, nxt_pad)

                    bx = augment_batch(
                        ms_dev,
                        dct_t,
                        mel_ramp,
                        vtlp_hz,
                        vtlp_c0,
                        vtlp_step,
                        low_taper,
                        band_idx,
                        time_idx,
                    )
                    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                        pred = network(bx)[:, LOOKAHEAD:]
                    pred = pred.float()
                    bsoft = tgt_dev[:, :, :5]
                    bconf = tgt_dev[:, :, 5]
                    bctrl = tgt_dev[:, :, 6:10]
                    bcmask = tgt_dev[:, :, 10]
                    bvalid = tgt_dev[:, :, 11]

                    log_probs = nn.functional.log_softmax(pred[:, :, :5], dim=-1)
                    ce = torch.where(
                        y_dev >= 0,
                        -log_probs.gather(2, y_dev.long().clamp_min(0).unsqueeze(-1)).squeeze(-1),
                        0.0,
                    )
                    kl = -(bsoft * log_probs).sum(dim=-1)
                    rel_sum = bconf.sum().clamp_min(1.0)
                    vowel_loss = ((0.65 * ce + 0.35 * kl) * bconf).sum() / rel_sum

                    cl_loss = nn.functional.binary_cross_entropy_with_logits(
                        pred[:, :, 5], bctrl[:, :, 0], pos_weight=cl_pos_weight, reduction="none"
                    )
                    cm_sum = (bcmask * bvalid).sum().clamp_min(1.0)
                    closure_loss = 1.15 * (cl_loss * bcmask * bvalid).sum() / cm_sum

                    v_loss = nn.functional.binary_cross_entropy_with_logits(
                        pred[:, :, 6], bctrl[:, :, 1], pos_weight=voice_pos_weight, reduction="none"
                    )
                    val_sum = bvalid.sum().clamp_min(1.0)
                    voice_loss = 0.35 * (v_loss * bvalid).sum() / val_sum

                    ab_loss = nn.functional.binary_cross_entropy_with_logits(
                        pred[:, :, 7:], bctrl[:, :, 2:], reduction="none"
                    )
                    ab_mean = 0.30 * (ab_loss * bvalid.unsqueeze(-1)).sum() / (val_sum * 2.0)

                    loss = vowel_loss + closure_loss + voice_loss + ab_mean
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(network.parameters(), 3.0, foreach=True)
                    optimizer.step()
                    running += loss.detach() * val_sum
                    total_frames += val_sum
                schedule.step()
                if epoch >= ema_start:
                    if ema_model is None:
                        ema_model = AveragedModel(network, multi_avg_fn=get_ema_multi_avg_fn(0.88))
                    ema_model.update_parameters(network)
                if hasattr(torch, "xpu") and device.type == "xpu":
                    torch.xpu.empty_cache()
                if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
                    print(
                        f"Epoch {epoch + 1}/{epochs}, loss {float(running / total_frames.clamp_min(1.0)):.4f}",
                        flush=True,
                    )
        del utterances, bufs, buf_events

        if ema_model is not None:
            network.load_state_dict(ema_model.module.state_dict())
        payload = pack_pyk(network)
        rust.verify_weights(payload)
        network = network.to(device)

    network.eval()
    fleurs = recipe.assets.get("fleurs")
    metrics: dict[str, object] = {
        "seed": SEED,
        "recipe": recipe.name,
        "epochs": epochs,
        "format": "PYKO",
        "format_version": MODEL_FORMAT_VERSION,
        "quantization": f"int8_group{WEIGHT_GROUP_SIZE}_f16_scale",
        "architecture": {
            "features": FEATURES,
            "channels": TCN_CHANNELS,
            "blocks": TCN_BLOCKS,
            "kernel": TCN_KERNEL,
            "dilations": list(TCN_DILATIONS),
            "block": "swiglu_causal_tcn",
            "norm": "layernorm",
            "outputs": OUTPUTS,
            "lookahead_ticks": LOOKAHEAD,
            "weight_group_size": WEIGHT_GROUP_SIZE,
        },
        "fleurs_revision": fleurs.revision if fleurs else None,
        "device": str(device),
        "validation": {},
        "tool_versions": {
            "torch": torch.__version__,
            "torchaudio": torchaudio.__version__,
            "numpy": np.__version__,
        },
        **recipe.revision_metadata(),
        "alignment": "trilingual_ctc_with_teacher_distillation",
        "normalization": "speech_gated_logmel32_cmvn_dct16_delta16",
        "weight_layout": "channel_last_causal_swiglu_tcn",
        "publish_files": list(recipe.publish_filenames()),
    }

    with torch.inference_mode():
        for corpus in eval_corpora:
            name = corpus.name
            with np.load(cache_dir / f"{name}-validation.npz") as data:
                val_uts_count = int(data["utterances"])
                val_uts = unpack_utterances(data)
            val_batches = build_length_buckets(
                val_uts, batch_size=96 if device.type != "cpu" else 64, rng=None
            )
            preds_list = []
            y_list = []
            ctrl_list = []
            lvl_list = []
            raw_x_sel = []
            for max_n, idxs, _ in val_batches:
                bx_np, by_np, bctrl_np, bvalid_np = _pack_eval_batch(val_uts, idxs, max_n)
                p = network(torch.from_numpy(bx_np).to(device))[:, LOOKAHEAD:].cpu().numpy()
                for row_i in range(len(bx_np)):
                    n = int(bvalid_np[row_i].sum())
                    preds_list.append(p[row_i, :n])
                    y_list.append(by_np[row_i, :n])
                    ctrl_list.append(bctrl_np[row_i, :n])
                    lvl_list.append(bx_np[row_i, :n, SCALAR_START])
                    sel = by_np[row_i, :n] >= 0
                    if sel.any():
                        raw_x_sel.append(bx_np[row_i, :n][sel])

            pred = np.concatenate(preds_list)
            y_validation = np.concatenate(y_list)
            ctrl_val = np.concatenate(ctrl_list)
            lvl_val = np.concatenate(lvl_list)

            selected = y_validation >= 0
            dsp_pred = rust.dsp_vowels(np.concatenate(raw_x_sel)) if selected.any() else None
            metrics["validation"][name] = compute_validation_metrics(
                pred,
                y_validation,
                ctrl_val,
                lvl_val,
                dsp_pred=dsp_pred,
                val_uts_count=val_uts_count,
                train_uts_count=train_meta[name]["utterances"] if name in train_meta else 0,
            )

    weights_path.write_bytes(payload)
    metrics["sha256"] = hashlib.sha256(payload).hexdigest()
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(recipe.model_card, output / "README.md")
    for license_path in recipe.license_files:
        shutil.copyfile(license_path, output / license_path.name)
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics
