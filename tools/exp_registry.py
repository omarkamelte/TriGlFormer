import csv
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml

SWINTRINET_EXPERIMENT_ROOT = Path("/content/drive/MyDrive/my_models/experiments")


def _default_exp_root(exp_root: Optional[os.PathLike] = None) -> Path:
    """Match SwinTriNet's Colab Drive experiment location when available."""
    if exp_root is None:
        exp_root = os.environ.get("EXP_ROOT")
    if exp_root:
        root = Path(exp_root)
        if str(root) != "experiments":
            return root
    if SWINTRINET_EXPERIMENT_ROOT.parent.exists():
        return SWINTRINET_EXPERIMENT_ROOT
    return Path("experiments")


def _git_info(cwd: Optional[str] = None) -> Dict[str, Any]:
    try:
        kw = {"cwd": cwd} if cwd else {}
        h = subprocess.check_output(["git", "rev-parse", "HEAD"], **kw).decode().strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], **kw).decode().strip())
        return {"hash": h, "dirty": dirty}
    except Exception:
        return {"hash": "NO_GIT", "dirty": True}


def _config_to_dict(cfg_module) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in dir(cfg_module):
        if k.startswith("_"):
            continue
        v = getattr(cfg_module, k)
        if callable(v) or hasattr(v, "__module__") and getattr(v, "__module__", "").startswith(("torch", "geoseg")):
            out[k] = repr(v)
            continue
        try:
            json.dumps(v)
            out[k] = v
        except TypeError:
            if is_dataclass(v):
                out[k] = asdict(v)
            else:
                out[k] = repr(v)
    return out


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _read_git_info(path: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    except Exception:
        pass
    return out


def _short_name(value: Any) -> str:
    if value is None:
        return ""
    text = str(value)
    if "(" in text:
        text = text.split("(", 1)[0]
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return text.strip("<> '\"")


def _flatten_metric_dict(row: Dict[str, Any], prefix: str, values: Any) -> None:
    if not isinstance(values, dict):
        return
    for name, value in values.items():
        try:
            row[f"{prefix}_{name}"] = float(value)
        except (TypeError, ValueError):
            row[f"{prefix}_{name}"] = value


def _format_ids(values: Any) -> str:
    if isinstance(values, (list, tuple)):
        return " ".join(str(v) for v in values)
    return "" if values is None else str(values)


def build_ablation_rows(exp_root: Optional[os.PathLike] = None) -> list[Dict[str, Any]]:
    """Collect one ablation row from each experiment ``summary.json``."""
    root = _default_exp_root(exp_root)
    rows: list[Dict[str, Any]] = []
    for summary_path in sorted(root.glob("*/summary.json")):
        exp_dir = summary_path.parent
        summary = _read_json(summary_path)
        config = _read_json(exp_dir / "config.json")
        git_info = _read_git_info(exp_dir / "git_info.txt")

        run_name = summary.get("run_name") or config.get("weights_name") or exp_dir.name.rsplit("_", 1)[0]
        git_hash = summary.get("git_hash") or git_info.get("hash", "NO_GIT")
        row: Dict[str, Any] = {
            "exp_tag": summary.get("exp_tag", exp_dir.name),
            "run_name": run_name,
            "variant": summary.get("variant", summary.get("model", "")),
            "model": summary.get("model", ""),
            "dataset": summary.get("dataset", ""),
            "completed": summary.get("completed", ""),
            "git_hash": git_hash,
            "git_dirty": summary.get("git_dirty", git_info.get("dirty", "")),
            "test_OA": summary.get("test_OA", ""),
            "test_F1": summary.get("test_F1", ""),
            "test_mIoU": summary.get("test_mIoU", ""),
            "test_average_excludes": summary.get("test_average_excludes", ""),
            "tta": summary.get("tta", ""),
            "loss_name": summary.get("loss_name") or _short_name(config.get("loss")),
            "optimizer_name": summary.get("optimizer_name") or _short_name(config.get("optimizer")),
            "scheduler_name": summary.get("scheduler_name") or _short_name(config.get("lr_scheduler")),
            "lr": summary.get("lr", config.get("lr", "")),
            "backbone_lr": summary.get("backbone_lr", config.get("backbone_lr", "")),
            "weight_decay": summary.get("weight_decay", config.get("weight_decay", "")),
            "train_batch_size": summary.get("train_batch_size", config.get("train_batch_size", "")),
            "effective_batch_size": summary.get("effective_batch_size", ""),
            "train_area_ids": _format_ids(summary.get("train_area_ids")),
            "val_area_ids": _format_ids(summary.get("val_area_ids")),
            "test_area_ids": _format_ids(summary.get("test_area_ids")),
            "test_confusion_matrix_csv": summary.get("test_confusion_matrix_csv", ""),
            "test_confusion_matrix_json": summary.get("test_confusion_matrix_json", ""),
            "weights_path": summary.get("weights_path", ""),
            "history_path": summary.get("history_path", ""),
        }
        _flatten_metric_dict(row, "test_F1", summary.get("test_F1_per_class"))
        _flatten_metric_dict(row, "test_IoU", summary.get("test_IoU_per_class"))
        rows.append(row)
    return rows


def write_ablation_table(
    exp_root: Optional[os.PathLike] = None,
    out_name: str = "ABLATION_TABLE.csv",
) -> Path:
    """Rebuild the Drive-level ablation CSV from all experiment summaries."""
    root = _default_exp_root(exp_root)
    rows = build_ablation_rows(root)
    path = root / out_name
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    with open(path, "w", newline="", encoding="utf-8") as f:
        if fieldnames:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    print(f"[exp_registry] Ablation table updated: {path} ({len(rows)} runs)")
    return path


class ExperimentRegistry:
    """SwinTriNet-style experiment tracking for GeoSeg.

    Layout written under ``exp_root/<run_name>_<timestamp>/``.
    In Colab, the default root matches SwinTriNet:
    ``/content/drive/MyDrive/my_models/experiments``.

    Files:
        git_info.txt
        config.json
        command.txt
        environment.txt
        <run_name>.pth        (best weights, written by the trainer/callback)
        <run_name>.pkl        (history dict, written by the callback)
        <run_name>_resume.yaml (latest-best resume hparams)
        summary.json          (final best-metric snapshot)
    Plus one row appended to ``exp_root/INDEX.csv``.
    """

    def __init__(
        self,
        exp_root: Optional[os.PathLike],
        run_name: str,
        cfg_module: Optional[Any] = None,
        cfg_module_path: Optional[os.PathLike] = None,
    ):
        self.exp_root = _default_exp_root(exp_root)
        self.run_name = run_name
        self.cfg_module = cfg_module
        self.cfg_module_path = Path(cfg_module_path) if cfg_module_path else None

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.exp_dir = self.exp_root / f"{run_name}_{stamp}"
        self._started = False

    @property
    def history_path(self) -> Path:
        return self.exp_dir / f"{self.run_name}.pkl"

    @property
    def weights_path(self) -> Path:
        return self.exp_dir / f"{self.run_name}.pth"

    @property
    def resume_yaml_path(self) -> Path:
        return self.exp_dir / f"{self.run_name}_resume.yaml"

    @property
    def test_confusion_matrix_csv_path(self) -> Path:
        return self.exp_dir / "test_confusion_matrix.csv"

    @property
    def test_confusion_matrix_json_path(self) -> Path:
        return self.exp_dir / "test_confusion_matrix.json"

    def start(self) -> Path:
        if self._started:
            return self.exp_dir
        self.exp_dir.mkdir(parents=True, exist_ok=True)

        gi = _git_info()
        (self.exp_dir / "git_info.txt").write_text(
            f"hash: {gi['hash']}\ndirty: {gi['dirty']}\n",
            encoding="utf-8",
        )

        cfg_dict: Dict[str, Any] = {}
        if self.cfg_module is not None:
            cfg_dict = _config_to_dict(self.cfg_module)
        if self.cfg_module_path is not None:
            cfg_dict["__config_file__"] = str(self.cfg_module_path)
        (self.exp_dir / "config.json").write_text(
            json.dumps(cfg_dict, indent=2, default=str),
            encoding="utf-8",
        )

        (self.exp_dir / "command.txt").write_text(" ".join(sys.argv), encoding="utf-8")
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        (self.exp_dir / "environment.txt").write_text(
            f"python: {platform.python_version()}\n"
            f"torch: {torch.__version__}\n"
            f"cuda: {torch.version.cuda}\n"
            f"gpu: {gpu}\n",
            encoding="utf-8",
        )

        self._git_hash = gi["hash"]
        self._git_dirty = gi["dirty"]
        self._started = True
        print(f"[exp_registry] Experiment registered: {self.exp_dir}")
        return self.exp_dir

    def write_summary(self, summary: Dict[str, Any]) -> Path:
        out = dict(summary)
        out.setdefault("exp_tag", self.exp_dir.name)
        out.setdefault("run_name", self.run_name)
        out.setdefault("git_hash", getattr(self, "_git_hash", "NO_GIT")[:7])
        out.setdefault("git_dirty", getattr(self, "_git_dirty", True))
        out.setdefault("completed", datetime.now().isoformat(timespec="seconds"))

        path = self.exp_dir / "summary.json"
        path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        print(f"[exp_registry] Summary saved: {path}")
        try:
            write_ablation_table(self.exp_root)
        except Exception as e:
            print(f"[exp_registry] Ablation table update skipped: {e}")
        return path

    def append_index(self, row: Dict[str, Any]) -> Path:
        idx = self.exp_root / "INDEX.csv"
        full = dict(row)
        full.setdefault("exp_tag", self.exp_dir.name)
        full.setdefault("run_name", self.run_name)
        full.setdefault("git_hash", getattr(self, "_git_hash", "NO_GIT")[:7])
        full.setdefault("completed", datetime.now().isoformat(timespec="seconds"))

        idx.parent.mkdir(parents=True, exist_ok=True)
        write_header = not idx.exists()
        with open(idx, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(full.keys()))
            if write_header:
                w.writeheader()
            w.writerow(full)
        print(f"[exp_registry] INDEX appended: {idx}")
        return idx

    def save_resume_yaml(self, payload: Dict[str, Any]) -> Path:
        with open(self.resume_yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(payload, f, sort_keys=False)
        return self.resume_yaml_path

    def save_confusion_matrix(
        self,
        matrix: Any,
        classes: Any,
        split: str = "test",
    ) -> Dict[str, str]:
        """Save a raw confusion matrix for one evaluated split.

        Rows are ground-truth classes and columns are predicted classes.
        """
        rows = matrix.tolist() if hasattr(matrix, "tolist") else matrix
        labels = list(classes)
        csv_path = self.exp_dir / f"{split}_confusion_matrix.csv"
        json_path = self.exp_dir / f"{split}_confusion_matrix.json"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["gt\\pred", *labels])
            for label, row in zip(labels, rows):
                writer.writerow([label, *row])

        payload = {
            "split": split,
            "classes": labels,
            "row_axis": "ground_truth",
            "column_axis": "prediction",
            "matrix": rows,
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[exp_registry] {split} confusion matrix saved: {csv_path}")
        return {
            f"{split}_confusion_matrix_csv": str(csv_path),
            f"{split}_confusion_matrix_json": str(json_path),
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Rebuild ablation CSV from experiment summaries.")
    parser.add_argument(
        "--exp-root",
        default=None,
        help="Experiment root containing */summary.json. Defaults to EXP_ROOT or Drive experiments.",
    )
    parser.add_argument(
        "--out-name",
        default="ABLATION_TABLE.csv",
        help="Output CSV filename under exp-root.",
    )
    args = parser.parse_args()
    write_ablation_table(args.exp_root, args.out_name)
