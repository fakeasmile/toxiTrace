#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 stance_labels.csv 微调 RoBERTa 4 类 stance 分类器。

输入：
  data/processed/TOXICN/stance_labels/stance_labels.csv
  data/processed/TOXICN/stance_labels/../train.json（CBM data/train.json）

输出：
  results/stance_roberta/<timestamp>/
    metrics_by_run.csv
    metrics_aggregate.csv
    val_predictions.csv
    confusion_matrix.csv
    stance_probs_all.csv   # 全部 train/val 的 stance 概率，供 train_stance_aux_head.py 使用
    best_model.pt
    report.txt
    run_meta.json

不碰 test。
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.utils.class_weight import compute_class_weight

CBM_DIR = Path(__file__).resolve().parent / (
    "INDEPENDENT_CBM_TrueIndependent_8_2_FinalTest_v1.0.0"
)
TRAIN_JSON = CBM_DIR / "data" / "train.json"
SPLIT_CSV = (
    CBM_DIR
    / "outputs"
    / "independent_true_seed20261122"
    / "train_validation_split.csv"
)
DEFAULT_STANCE = (
    Path(__file__).resolve().parent.parent
    / "data" / "processed" / "TOXICN" / "stance_labels" / "stance_labels.csv"
)
DEFAULT_MODEL = Path(r"D:\models\chinese-roberta-wwm-ext")

STANCES = ["use", "mention", "oppose", "none"]
STANCE_TO_ID = {s: i for i, s in enumerate(STANCES)}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stance_csv", type=Path, default=DEFAULT_STANCE)
    p.add_argument("--train_json", type=Path, default=TRAIN_JSON)
    p.add_argument("--split_csv", type=Path, default=SPLIT_CSV)
    p.add_argument("--model_path", type=Path, default=DEFAULT_MODEL)
    p.add_argument(
        "--out_dir",
        type=Path,
        default=None,
        help="默认 results/stance_roberta/<timestamp>",
    )
    p.add_argument("--seeds", type=str, default="729,1136,1196")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--max_length", type=int, default=192)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return p.parse_args()


def resolve_device(name):
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class StanceDataset(Dataset):
    def __init__(self, enc, labels, ids):
        self.enc = enc
        self.labels = np.asarray(labels, dtype=np.int64)
        self.ids = list(ids)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {
            "input_ids": self.enc["input_ids"][i],
            "attention_mask": self.enc["attention_mask"][i],
            "label": int(self.labels[i]),
        }


def make_collate(tokenizer):
    def fn(batch):
        toks = tokenizer.pad(
            [
                {
                    "input_ids": x["input_ids"],
                    "attention_mask": x["attention_mask"],
                }
                for x in batch
            ],
            padding=True,
            return_tensors="pt",
        )
        return {
            "input_ids": toks["input_ids"],
            "attention_mask": toks["attention_mask"],
            "labels": torch.tensor([x["label"] for x in batch], dtype=torch.long),
        }

    return fn


def load_data(args, tokenizer):
    raw = json.loads(args.train_json.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or len(raw) != 9600:
        raise ValueError("train.json 必须是 9600 行的 list")
    text_df = pd.DataFrame(raw)
    text_df.insert(0, "id", [f"TOXICN_train_{i:04d}" for i in range(len(text_df))])
    if "content" not in text_df.columns:
        raise ValueError("train.json 缺少 content")

    stance = pd.read_csv(args.stance_csv, encoding="utf-8-sig")
    need = {"id", "split", "stance", "valid"}
    if not need.issubset(stance.columns):
        raise ValueError(f"stance_csv 缺少列：{need - set(stance.columns)}")
    stance = stance[stance["valid"] == 1].copy()
    unknown = set(stance["stance"]) - set(STANCES)
    if unknown:
        raise ValueError(f"未知 stance：{unknown}")
    stance["label"] = stance["stance"].map(STANCE_TO_ID)
    df = stance.merge(text_df[["id", "content"]], on="id", how="inner", validate="one_to_one")
    if len(df) != len(stance):
        raise ValueError("stance 与 train.json 没有完全对齐")

    tr = df[df["split"] == "train"].reset_index(drop=True)
    va = df[df["split"] == "validation"].reset_index(drop=True)
    if len(tr) == 0 or len(va) == 0:
        raise ValueError("train/validation 为空")
    return df, tr, va, text_df


def tokenize(tokenizer, texts, max_length):
    return tokenizer(
        [str(x) for x in texts],
        truncation=True,
        max_length=max_length,
        padding=False,
        add_special_tokens=True,
    )


def train_one(
    model,
    tr_enc,
    tr_y,
    tr_ids,
    va_enc,
    va_y,
    va_ids,
    tokenizer,
    args,
    device,
    seed,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_ds = StanceDataset(tr_enc, tr_y, tr_ids)
    val_ds = StanceDataset(va_enc, va_y, va_ids)
    collate = make_collate(tokenizer)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate,
    )

    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    total_steps = max(1, args.epochs * len(train_loader))
    warmup = int(total_steps * args.warmup_ratio)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min((s + 1) / max(1, warmup), max(0.0, (total_steps - s) / max(1, total_steps - warmup))),
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    classes = np.arange(len(STANCES))
    weights = compute_class_weight(
        class_weight="balanced", classes=classes, y=tr_y
    )
    weights = np.nan_to_num(weights, nan=1.0).astype(np.float32)
    loss_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(weights, device=device))

    best = -1.0
    best_state = None
    best_epoch = 0
    bad = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda", dtype=torch.float16, enabled=use_amp
            ):
                logits = model(
                    input_ids=input_ids, attention_mask=attention_mask
                ).logits
            loss = loss_fn(logits.float(), labels)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

        model.eval()
        preds = []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                with torch.autocast(
                    device_type="cuda", dtype=torch.float16, enabled=use_amp
                ):
                    logits = model(
                        input_ids=input_ids, attention_mask=attention_mask
                    ).logits
                preds.append(logits.float().argmax(dim=1).cpu().numpy())
        pred = np.concatenate(preds)
        f1 = float(f1_score(va_y, pred, average="macro", zero_division=0))
        if f1 > best + 1e-6:
            best = f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                break

    if best_state is None:
        raise RuntimeError("无 best state")
    model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch, best


@torch.no_grad()
def predict_probs(model, enc, ids, tokenizer, args, device):
    ds = StanceDataset(enc, np.zeros(len(ids), dtype=np.int64), ids)
    collate = make_collate(tokenizer)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate,
    )
    out = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.autocast(
            device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")
        ):
            logits = model(
                input_ids=input_ids, attention_mask=attention_mask
            ).logits
        out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(out, axis=0)


def main():
    args = parse_args()
    device = resolve_device(args.device)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = args.out_dir or (
        Path(__file__).resolve().parent.parent
        / "results"
        / "stance_roberta"
        / stamp
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.model_path.is_dir():
        raise FileNotFoundError(f"模型目录不存在：{args.model_path}")

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(args.model_path), local_files_only=True
    )
    df, tr, va, text_df = load_data(args, tokenizer)
    tr_enc = tokenize(tokenizer, tr["content"], args.max_length)
    va_enc = tokenize(tokenizer, va["content"], args.max_length)

    rows = []
    best_overall = -1.0
    best_seed = None
    best_state = None
    best_epoch = 0
    for seed in seeds:
        model = AutoModelForSequenceClassification.from_pretrained(
            str(args.model_path),
            num_labels=len(STANCES),
            local_files_only=True,
        ).to(device)
        model, ep, f1 = train_one(
            model,
            tr_enc, tr["label"].to_numpy(int), tr["id"].tolist(),
            va_enc, va["label"].to_numpy(int), va["id"].tolist(),
            tokenizer, args, device, seed,
        )
        probs = predict_probs(model, va_enc, va["id"].tolist(), tokenizer, args, device)
        pred = probs.argmax(1)
        y = va["label"].to_numpy(int)
        acc = float(accuracy_score(y, pred))
        mf1 = float(f1_score(y, pred, average="macro", zero_division=0))
        rows.append(
            {
                "seed": seed,
                "accuracy": acc,
                "macro_f1": mf1,
                "best_epoch": ep,
                "n_train": len(tr),
                "n_val": len(va),
            }
        )
        if mf1 > best_overall + 1e-6:
            best_overall = mf1
            best_seed = seed
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = ep
        print(f"[done] seed={seed} acc={acc:.4f} macroF1={mf1:.4f}", flush=True)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "metrics_by_run.csv", index=False, encoding="utf-8-sig")
    agg = metrics[["accuracy", "macro_f1"]].agg(["mean", "std"]).reset_index()
    agg.to_csv(out_dir / "metrics_aggregate.csv", index=False, encoding="utf-8-sig")

    # 用 best seed 重新加载，输出 val 预测与全量 train/val stance 概率
    model = AutoModelForSequenceClassification.from_pretrained(
        str(args.model_path), num_labels=len(STANCES), local_files_only=True
    ).to(device)
    model.load_state_dict(best_state)
    model.eval()

    va_probs = predict_probs(model, va_enc, va["id"].tolist(), tokenizer, args, device)
    va_pred = va_probs.argmax(1)
    y = va["label"].to_numpy(int)
    val_out = va[["id", "toxic_true", "stance", "label"]].copy()
    val_out["pred_label"] = va_pred
    val_out["pred_stance"] = [STANCES[i] for i in va_pred]
    for j, s in enumerate(STANCES):
        val_out[f"prob_{s}"] = va_probs[:, j]
    val_out.to_csv(out_dir / "val_predictions.csv", index=False, encoding="utf-8-sig")

    cm = confusion_matrix(y, va_pred, labels=np.arange(len(STANCES)))
    pd.DataFrame(
        cm, index=STANCES, columns=STANCES
    ).to_csv(out_dir / "confusion_matrix.csv", encoding="utf-8-sig")

    # 全部 train/val 的 stance 概率，供 toxicity head 使用
    split = pd.read_csv(args.split_csv, encoding="utf-8-sig")
    all_df = text_df.merge(split[["id", "split"]], on="id", how="inner", validate="one_to_one")
    all_enc = tokenize(tokenizer, all_df["content"], args.max_length)
    all_probs = predict_probs(
        model, all_enc, all_df["id"].tolist(), tokenizer, args, device
    )
    prob_df = all_df[["id", "split"]].copy()
    for j, s in enumerate(STANCES):
        prob_df[f"prob_{s}"] = all_probs[:, j]
    prob_df.to_csv(out_dir / "stance_probs_all.csv", index=False, encoding="utf-8-sig")

    torch.save(
        {
            "state_dict": best_state,
            "stances": STANCES,
            "model_path": str(args.model_path),
            "best_seed": best_seed,
            "best_epoch": best_epoch,
            "val_macro_f1": best_overall,
        },
        out_dir / "best_model.pt",
    )

    lines = []
    lines.append("RoBERTa stance 分类：4 类微调")
    lines.append("=" * 76)
    lines.append(f"时间：{time.strftime('%Y-%m-%dT%H:%M:%S')}")
    lines.append(f"model：{args.model_path}")
    lines.append(f"device：{device}；seeds={seeds}")
    lines.append(f"stance labeled train={len(tr)} val={len(va)}")
    lines.append(
        f"stance 分布 train={tr['stance'].value_counts().to_dict()} "
        f"val={va['stance'].value_counts().to_dict()}"
    )
    lines.append("")
    lines.append("结果")
    lines.append("-" * 76)
    for _, r in metrics.iterrows():
        lines.append(
            f"seed={int(r['seed'])} Acc={r['accuracy']:.4f} "
            f"MacroF1={r['macro_f1']:.4f} best_epoch={int(r['best_epoch'])}"
        )
    lines.append("")
    lines.append(f"best seed={best_seed} val MacroF1={best_overall:.4f}")
    lines.append("")
    lines.append("val 分类报告")
    lines.append("-" * 76)
    lines.append(
        classification_report(
            y, va_pred, labels=np.arange(len(STANCES)),
            target_names=STANCES, zero_division=0,
        )
    )
    lines.append("")
    lines.append("说明")
    lines.append("-" * 76)
    lines.append("stance_probs_all.csv 覆盖全部 train/val，供 train_stance_aux_head.py 使用。")
    lines.append("不碰 test。")
    (out_dir / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    meta = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model_path": str(args.model_path),
        "seeds": seeds,
        "best_seed": best_seed,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_overall,
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "stances": STANCES,
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n".join(lines), flush=True)
    print(f"[done] {out_dir}", flush=True)


if __name__ == "__main__":
    main()
