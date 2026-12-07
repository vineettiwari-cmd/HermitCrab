import os
import ast
import json
import math
import random
import platform
import sys
import time
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import dgl
from torch.utils.data import Dataset, DataLoader
from jarvis.core.atoms import Atoms
from jarvis.core.graphs import Graph
from alignn.models.alignn import ALIGNN, ALIGNNConfig
BASE_DIR = str(__import__('pathlib').Path(__file__).resolve().parents[1]) + "/"
SPLITS_DIR = os.path.join(BASE_DIR, "data", "splits")
MODEL_DIR = os.path.join(BASE_DIR, "models", "alignn_teacher")
os.makedirs(MODEL_DIR, exist_ok=True)
TRAIN_FILE = os.path.join(SPLITS_DIR, "teacher_train.csv")
VAL_FILE = os.path.join(SPLITS_DIR, "teacher_val.csv")
TEST_FILE = os.path.join(SPLITS_DIR, "teacher_test.csv")
BEST_CHECKPOINT_PATH = os.path.join(MODEL_DIR, "alignn_teacher_bandgap_best.pt")
FINAL_MODEL_PATH = os.path.join(MODEL_DIR, "alignn_teacher_bandgap_final.pt")
HISTORY_PATH = os.path.join(MODEL_DIR, "alignn_teacher_training_history.csv")
TEST_PREDICTIONS_PATH = os.path.join(MODEL_DIR, "alignn_teacher_test_predictions.csv")
VAL_PREDICTIONS_PATH = os.path.join(MODEL_DIR, "alignn_teacher_val_predictions.csv")
METRICS_PATH = os.path.join(MODEL_DIR, "alignn_teacher_metrics.json")
CONFIG_PATH = os.path.join(MODEL_DIR, "alignn_teacher_run_config.json")
RANDOM_SEED = 42
BATCH_SIZE = 16
NUM_EPOCHS = 50
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-5
NUM_WORKERS = 8
PATIENCE = 10
LR_PATIENCE = 8
LR_FACTOR = 0.5
MIN_LR = 1e-7
GRADIENT_CLIP_NORM = 5.0
GRAPH_CUTOFF = 8.0
MAX_NEIGHBORS = 12
ATOM_FEATURES = "cgcnn"
TARGET_COLUMN = "bandgap_eV"
TIER_COLUMN = "tier"
FORMULA_COLUMN = "formula"
COMPOSITION_COLUMN = "composition_group_id"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
set_seed(RANDOM_SEED)
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = True
def parse_value(value):
    if isinstance(value, (list, tuple, dict, np.ndarray)):
        return value
    if pd.isna(value):
        raise ValueError("Encountered NaN structure field")
    text = str(value).strip()
    if not text:
        raise ValueError("Encountered empty structure field")
    try:
        return json.loads(text)
    except Exception:
        pass
    try:
        return ast.literal_eval(text)
    except Exception as exc:
        raise ValueError(f"Could not parse structure field: {text[:300]}") from exc
def normalize_pbc(pbc):
    if isinstance(pbc, bool):
        return [pbc, pbc, pbc]
    pbc = list(pbc)
    if len(pbc) != 3:
        raise ValueError(f"pbc must contain exactly 3 values, got {len(pbc)}")
    return [bool(x) for x in pbc]
def row_to_atoms(row):
    elements = list(parse_value(row["elements"]))
    positions = np.asarray(parse_value(row["positions"]), dtype=np.float64)
    cell = np.asarray(parse_value(row["cell"]), dtype=np.float64)
    pbc = normalize_pbc(parse_value(row["pbc"]))
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"positions must have shape [N,3], got {positions.shape}")
    if cell.shape != (3, 3):
        raise ValueError(f"cell must have shape [3,3], got {cell.shape}")
    if len(elements) != len(positions):
        raise ValueError(f"elements/positions mismatch: {len(elements)} vs {len(positions)}")
    if len(elements) == 0:
        raise ValueError("Structure contains zero atoms")
    if not np.isfinite(positions).all():
        raise ValueError("positions contain NaN or infinity")
    if not np.isfinite(cell).all():
        raise ValueError("cell contains NaN or infinity")
    atoms = Atoms(
        elements=elements,
        coords=positions.tolist(),
        lattice_mat=cell.tolist(),
        cartesian=True,
        props=None,
    )
    try:
        atoms.pbc = pbc
    except Exception:
        pass
    return atoms, pbc
def validate_graph(g, lg):
    required_node_features = ["atom_features"]
    required_edge_features = ["r"]
    required_line_edge_features = ["h"]
    for key in required_node_features:
        if key not in g.ndata:
            raise RuntimeError(f"Atom graph missing node feature '{key}'")
    for key in required_edge_features:
        if key not in g.edata:
            raise RuntimeError(f"Atom graph missing edge feature '{key}'")
    for key in required_line_edge_features:
        if key not in lg.edata:
            raise RuntimeError(f"Line graph missing edge feature '{key}'")
class ALIGNNBandgapDataset(Dataset):
    def __init__(self, csv_file, split_name):
        self.csv_file = csv_file
        self.split_name = split_name
        print("=" * 100)
        print(f"LOADING {split_name.upper()} DATASET")
        print("=" * 100)
        print(csv_file)
        df = pd.read_csv(csv_file, low_memory=False)
        print(f"Rows loaded: {len(df):,}")
        required_columns = [
            TARGET_COLUMN,
            "elements",
            "positions",
            "cell",
            "pbc",
            COMPOSITION_COLUMN,
        ]
        missing_columns = [c for c in required_columns if c not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
        before = len(df)
        df = df.dropna(subset=[
            TARGET_COLUMN,
            "elements",
            "positions",
            "cell",
            "pbc",
            COMPOSITION_COLUMN,
        ]).copy()
        df = df[np.isfinite(df[TARGET_COLUMN])].copy()
        removed = before - len(df)
        if len(df) == 0:
            raise RuntimeError(f"{split_name} dataset contains zero valid samples")
        if removed > 0:
            print(f"Rows removed during basic validation: {removed:,}")
        self.df = df.reset_index(drop=True)
        self._print_statistics()
    def _print_statistics(self):
        values = self.df[TARGET_COLUMN].to_numpy(dtype=np.float64)
        print(f"Usable rows: {len(self.df):,}")
        print(f"Unique compositions: {self.df[COMPOSITION_COLUMN].nunique():,}")
        print(f"Target mean: {values.mean():.6f} eV")
        print(f"Target std: {values.std(ddof=1):.6f} eV")
        print(f"Target min: {values.min():.6f} eV")
        print(f"Target max: {values.max():.6f} eV")
        if TIER_COLUMN in self.df.columns:
            print("Tier distribution:")
            print(self.df[TIER_COLUMN].value_counts(dropna=False).sort_index().to_string())
    def __len__(self):
        return len(self.df)
    def __getitem__(self, index):
        row = self.df.iloc[index]
        atoms, pbc = row_to_atoms(row)
        g, lg = Graph.atom_dgl_multigraph(
            atoms=atoms,
            neighbor_strategy="k-nearest",
            cutoff=GRAPH_CUTOFF,
            max_neighbors=MAX_NEIGHBORS,
            atom_features=ATOM_FEATURES,
            compute_line_graph=True,
        )
        validate_graph(g, lg)
        target = torch.tensor(float(row[TARGET_COLUMN]), dtype=torch.float32)
        lattice = torch.tensor(np.asarray(atoms.lattice_mat, dtype=np.float32), dtype=torch.float32)
        formula = str(row[FORMULA_COLUMN]) if FORMULA_COLUMN in row.index and pd.notna(row[FORMULA_COLUMN]) else ""
        tier = str(row[TIER_COLUMN]) if TIER_COLUMN in row.index and pd.notna(row[TIER_COLUMN]) else ""
        composition_id = str(row[COMPOSITION_COLUMN])
        return {
            "graph": g,
            "line_graph": lg,
            "lattice": lattice,
            "target": target,
            "formula": formula,
            "tier": tier,
            "composition_group_id": composition_id,
            "pbc": pbc,
        }
def alignn_collate(batch):
    graphs = [item["graph"] for item in batch]
    line_graphs = [item["line_graph"] for item in batch]
    lattices = torch.stack([item["lattice"] for item in batch], dim=0)
    targets = torch.stack([item["target"] for item in batch], dim=0)
    return {
        "graph": dgl.batch(graphs),
        "line_graph": dgl.batch(line_graphs),
        "lattice": lattices,
        "target": targets,
        "formula": [item["formula"] for item in batch],
        "tier": [item["tier"] for item in batch],
        "composition_group_id": [item["composition_group_id"] for item in batch],
        "pbc": [item["pbc"] for item in batch],
    }
def create_loader(dataset, shuffle):
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        collate_fn=alignn_collate,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(NUM_WORKERS > 0),
    )
def regression_metrics(predictions, targets):
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    errors = predictions - targets
    mse = float(np.mean(errors ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(errors)))
    bias = float(np.mean(errors))
    error_std = float(np.std(errors, ddof=1)) if len(errors) > 1 else 0.0
    if len(targets) > 1 and np.var(targets) > 0:
        r2 = float(1.0 - np.sum(errors ** 2) / np.sum((targets - np.mean(targets)) ** 2))
    else:
        r2 = float("nan")
    if len(targets) > 1 and np.std(targets) > 0 and np.std(predictions) > 0:
        pearson_r = float(np.corrcoef(targets, predictions)[0, 1])
    else:
        pearson_r = float("nan")
    return {
        "n_samples": int(len(targets)),
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "bias": bias,
        "error_std": error_std,
        "r2": r2,
        "pearson_r": pearson_r,
    }
def print_metrics(title, metrics):
    print(title)
    print(f"N         : {metrics['n_samples']:,}")
    print(f"MSE       : {metrics['mse']:.6f} eV^2")
    print(f"RMSE      : {metrics['rmse']:.6f} eV")
    print(f"MAE       : {metrics['mae']:.6f} eV")
    print(f"Bias      : {metrics['bias']:.6f} eV")
    print(f"Error STD : {metrics['error_std']:.6f} eV")
    print(f"R^2       : {metrics['r2']:.6f}")
    print(f"Pearson r : {metrics['pearson_r']:.6f}")
def evaluate(model, loader, criterion):
    model.eval()
    all_predictions = []
    all_targets = []
    all_formulas = []
    all_tiers = []
    all_compositions = []
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for batch in loader:
            g = batch["graph"].to(DEVICE)
            lg = batch["line_graph"].to(DEVICE)
            lattice = batch["lattice"].to(DEVICE)
            targets = batch["target"].to(DEVICE).view(-1)
            predictions = model((g, lg, lattice)).view(-1)
            loss = criterion(predictions, targets)
            batch_size = targets.numel()
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            all_predictions.append(predictions.detach().cpu())
            all_targets.append(targets.detach().cpu())
            all_formulas.extend(batch["formula"])
            all_tiers.extend(batch["tier"])
            all_compositions.extend(batch["composition_group_id"])
    predictions = torch.cat(all_predictions).numpy()
    targets = torch.cat(all_targets).numpy()
    metrics = regression_metrics(predictions, targets)
    metrics["loss"] = float(total_loss / total_samples)
    prediction_df = pd.DataFrame({
        "composition_group_id": all_compositions,
        "formula": all_formulas,
        "tier": all_tiers,
        "target_bandgap_eV": targets,
        "predicted_bandgap_eV": predictions,
        "signed_error_eV": predictions - targets,
        "absolute_error_eV": np.abs(predictions - targets),
        "squared_error_eV2": (predictions - targets) ** 2,
    })
    per_tier_metrics = {}
    if len(set(all_tiers)) > 0:
        for tier_name in sorted(set(all_tiers)):
            if tier_name == "":
                continue
            mask = prediction_df["tier"].to_numpy() == tier_name
            if np.any(mask):
                per_tier_metrics[str(tier_name)] = regression_metrics(
                    predictions[mask],
                    targets[mask],
                )
    return metrics, per_tier_metrics, prediction_df
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    epoch_start_time = time.time()
    all_predictions = []
    all_targets = []
    total_loss = 0.0
    total_samples = 0
    for batch_index, batch in enumerate(loader, start=1):
        g = batch["graph"].to(DEVICE)
        lg = batch["line_graph"].to(DEVICE)
        lattice = batch["lattice"].to(DEVICE)
        targets = batch["target"].to(DEVICE).view(-1)
        optimizer.zero_grad(set_to_none=True)
        predictions = model((g, lg, lattice)).view(-1)
        if predictions.shape != targets.shape:
            raise RuntimeError(
                f"Prediction/target shape mismatch: {predictions.shape} vs {targets.shape}"
            )
        loss = criterion(predictions, targets)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRADIENT_CLIP_NORM,
        )
        optimizer.step()
        batch_size = targets.numel()
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        all_predictions.append(predictions.detach().cpu())
        all_targets.append(targets.detach().cpu())
        if batch_index % 100 == 0 or batch_index == len(loader):
            elapsed = time.time() - epoch_start_time
            average_time_per_batch = elapsed / batch_index
            remaining_batches = len(loader) - batch_index
            eta_seconds = average_time_per_batch * remaining_batches
            print(
                f"Batch {batch_index:5d}/{len(loader):5d} | "
                f"Loss={loss.item():.6f} | "
                f"GradNorm={float(gradient_norm):.4f} | "
                f"Elapsed={elapsed / 60:.1f} min | "
                f"ETA={eta_seconds / 60:.1f} min"
            )
    predictions = torch.cat(all_predictions).numpy()
    targets = torch.cat(all_targets).numpy()
    metrics = regression_metrics(predictions, targets)
    metrics["loss"] = float(total_loss / total_samples)
    return metrics
def get_environment_info():
    info = {
        "timestamp": datetime.now().isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "dgl_version": dgl.__version__,
        "device": str(DEVICE),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()
    return info
print("=" * 100)
print("ALIGNN TEACHER BANDGAP TRAINING")
print("=" * 100)
environment_info = get_environment_info()
for key, value in environment_info.items():
    print(f"{key}: {value}")
print("=" * 100)
print("LOADING DATASETS")
print("=" * 100)
train_dataset = ALIGNNBandgapDataset(TRAIN_FILE, "train")
val_dataset = ALIGNNBandgapDataset(VAL_FILE, "validation")
test_dataset = ALIGNNBandgapDataset(TEST_FILE, "test")
train_loader = create_loader(train_dataset, shuffle=True)
val_loader = create_loader(val_dataset, shuffle=False)
test_loader = create_loader(test_dataset, shuffle=False)
print("=" * 100)
print("VERIFYING FIRST TRAINING GRAPH")
print("=" * 100)
sample = train_dataset[0]
print(f"Atom graph nodes: {sample['graph'].num_nodes():,}")
print(f"Atom graph edges: {sample['graph'].num_edges():,}")
print(f"Line graph nodes: {sample['line_graph'].num_nodes():,}")
print(f"Line graph edges: {sample['line_graph'].num_edges():,}")
print(f"Atom feature shape: {tuple(sample['graph'].ndata['atom_features'].shape)}")
print(f"Bond vector shape: {tuple(sample['graph'].edata['r'].shape)}")
print(f"Angle feature shape: {tuple(sample['line_graph'].edata['h'].shape)}")
if sample["graph"].ndata["atom_features"].shape[-1] != 92:
    raise RuntimeError(
        f"Expected 92 atom features, found "
        f"{sample['graph'].ndata['atom_features'].shape[-1]}"
    )
print("=" * 100)
print("CREATING ALIGNN MODEL")
print("=" * 100)
config = ALIGNNConfig(
    name="alignn",
    alignn_layers=4,
    gcn_layers=4,
    atom_input_features=92,
    edge_input_features=80,
    triplet_input_features=40,
    embedding_features=64,
    hidden_features=256,
    output_features=1,
    link="identity",
    zero_inflated=False,
    classification=False,
    num_classes=2,
    extra_features=0,
)
model = ALIGNN(config=config).to(DEVICE)
num_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)
print(f"Trainable parameters: {num_parameters:,}")
criterion = nn.SmoothL1Loss(beta=1.0)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=LR_FACTOR,
    patience=LR_PATIENCE,
    min_lr=MIN_LR,
)
run_config = {
    "base_dir": BASE_DIR,
    "train_file": TRAIN_FILE,
    "val_file": VAL_FILE,
    "test_file": TEST_FILE,
    "random_seed": RANDOM_SEED,
    "batch_size": BATCH_SIZE,
    "num_epochs": NUM_EPOCHS,
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "num_workers": NUM_WORKERS,
    "early_stopping_patience": PATIENCE,
    "lr_patience": LR_PATIENCE,
    "lr_factor": LR_FACTOR,
    "min_lr": MIN_LR,
    "gradient_clip_norm": GRADIENT_CLIP_NORM,
    "graph_cutoff": GRAPH_CUTOFF,
    "max_neighbors": MAX_NEIGHBORS,
    "atom_features": ATOM_FEATURES,
    "target_column": TARGET_COLUMN,
    "tier_column": TIER_COLUMN,
    "composition_column": COMPOSITION_COLUMN,
    "loss_function": "SmoothL1Loss(beta=1.0)",
    "optimizer": "AdamW",
    "scheduler": "ReduceLROnPlateau",
    "selection_metric": "validation MAE",
    "model_config": config.model_dump(),
    "environment": environment_info,
    "dataset_sizes": {
        "train": len(train_dataset),
        "validation": len(val_dataset),
        "test": len(test_dataset),
    },
    "unique_compositions": {
        "train": int(train_dataset.df[COMPOSITION_COLUMN].nunique()),
        "validation": int(val_dataset.df[COMPOSITION_COLUMN].nunique()),
        "test": int(test_dataset.df[COMPOSITION_COLUMN].nunique()),
    },
}
with open(CONFIG_PATH, "w") as f:
    json.dump(run_config, f, indent=4, default=str)
print(f"Run configuration saved: {CONFIG_PATH}")
print("=" * 100)
print("STARTING TRAINING")
print("=" * 100)
best_val_mae = float("inf")
best_epoch = 0
epochs_without_improvement = 0
history = []
for epoch in range(1, NUM_EPOCHS + 1):
    print("=" * 100)
    print(f"EPOCH {epoch}/{NUM_EPOCHS}")
    print("=" * 100)
    train_metrics = train_one_epoch(
        model,
        train_loader,
        optimizer,
        criterion,
    )
    val_metrics, val_tier_metrics, val_prediction_df = evaluate(
        model,
        val_loader,
        criterion,
    )
    scheduler.step(val_metrics["mae"])
    current_lr = float(optimizer.param_groups[0]["lr"])
    print_metrics("TRAIN METRICS", train_metrics)
    print(f"Train Huber loss: {train_metrics['loss']:.6f}")
    print_metrics("VALIDATION METRICS", val_metrics)
    print(f"Validation Huber loss: {val_metrics['loss']:.6f}")
    print(f"Learning rate: {current_lr:.10f}")
    if len(val_tier_metrics) > 0:
        print("PER-TIER VALIDATION METRICS")
        for tier_name, tier_metrics in val_tier_metrics.items():
            print(f"{tier_name}:")
            print(
                f"N={tier_metrics['n_samples']:,} | "
                f"MAE={tier_metrics['mae']:.6f} eV | "
                f"RMSE={tier_metrics['rmse']:.6f} eV | "
                f"R2={tier_metrics['r2']:.6f}"
            )
    epoch_record = {
        "epoch": epoch,
        "learning_rate": current_lr,
        "train_loss": train_metrics["loss"],
        "train_mse": train_metrics["mse"],
        "train_rmse": train_metrics["rmse"],
        "train_mae": train_metrics["mae"],
        "train_r2": train_metrics["r2"],
        "val_loss": val_metrics["loss"],
        "val_mse": val_metrics["mse"],
        "val_rmse": val_metrics["rmse"],
        "val_mae": val_metrics["mae"],
        "val_r2": val_metrics["r2"],
        "val_pearson_r": val_metrics["pearson_r"],
    }
    history.append(epoch_record)
    pd.DataFrame(history).to_csv(HISTORY_PATH, index=False)
    if val_metrics["mae"] < best_val_mae:
        best_val_mae = float(val_metrics["mae"])
        best_epoch = epoch
        epochs_without_improvement = 0
        checkpoint = {
            "epoch": epoch,
            "best_val_mae": best_val_mae,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": config.model_dump(),
            "run_config": run_config,
            "validation_metrics": val_metrics,
            "validation_tier_metrics": val_tier_metrics,
        }
        torch.save(checkpoint, BEST_CHECKPOINT_PATH)
        val_prediction_df.to_csv(VAL_PREDICTIONS_PATH, index=False)
        print("NEW BEST CHECKPOINT")
        print(f"Best epoch: {best_epoch}")
        print(f"Best validation MAE: {best_val_mae:.6f} eV")
        print(f"Checkpoint: {BEST_CHECKPOINT_PATH}")
    else:
        epochs_without_improvement += 1
        print(
            f"No validation MAE improvement: "
            f"{epochs_without_improvement}/{PATIENCE}"
        )
    if epochs_without_improvement >= PATIENCE:
        print("EARLY STOPPING TRIGGERED")
        break
print("=" * 100)
print("LOADING BEST CHECKPOINT")
print("=" * 100)
if not os.path.exists(BEST_CHECKPOINT_PATH):
    raise RuntimeError("Best checkpoint was not created")
checkpoint = torch.load(BEST_CHECKPOINT_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
best_epoch = int(checkpoint["epoch"])
best_val_mae = float(checkpoint["best_val_mae"])
print(f"Best epoch: {best_epoch}")
print(f"Best validation MAE: {best_val_mae:.6f} eV")
print("=" * 100)
print("FINAL VALIDATION EVALUATION")
print("=" * 100)
final_val_metrics, final_val_tier_metrics, final_val_prediction_df = evaluate(
    model,
    val_loader,
    criterion,
)
print_metrics("FINAL VALIDATION METRICS", final_val_metrics)
print("=" * 100)
print("FINAL TEST EVALUATION")
print("=" * 100)
test_metrics, test_tier_metrics, test_prediction_df = evaluate(
    model,
    test_loader,
    criterion,
)
print_metrics("FINAL TEST METRICS", test_metrics)
if len(test_tier_metrics) > 0:
    print("PER-TIER TEST METRICS")
    for tier_name, tier_metrics in test_tier_metrics.items():
        print(f"{tier_name}:")
        print(
            f"N={tier_metrics['n_samples']:,} | "
            f"MAE={tier_metrics['mae']:.6f} eV | "
            f"RMSE={tier_metrics['rmse']:.6f} eV | "
            f"Bias={tier_metrics['bias']:.6f} eV | "
            f"R2={tier_metrics['r2']:.6f} | "
            f"Pearson r={tier_metrics['pearson_r']:.6f}"
        )
test_prediction_df.to_csv(TEST_PREDICTIONS_PATH, index=False)
final_model_output = {
    "model_state_dict": model.state_dict(),
    "config": config.model_dump(),
    "best_epoch": best_epoch,
    "best_validation_mae": best_val_mae,
    "final_validation_metrics": final_val_metrics,
    "final_validation_tier_metrics": final_val_tier_metrics,
    "test_metrics": test_metrics,
    "test_tier_metrics": test_tier_metrics,
    "run_config": run_config,
}
torch.save(final_model_output, FINAL_MODEL_PATH)
metrics_output = {
    "best_epoch": best_epoch,
    "best_validation_mae": best_val_mae,
    "final_validation_metrics": final_val_metrics,
    "final_validation_tier_metrics": final_val_tier_metrics,
    "test_metrics": test_metrics,
    "test_tier_metrics": test_tier_metrics,
    "train_samples": len(train_dataset),
    "validation_samples": len(val_dataset),
    "test_samples": len(test_dataset),
    "train_unique_compositions": int(train_dataset.df[COMPOSITION_COLUMN].nunique()),
    "validation_unique_compositions": int(val_dataset.df[COMPOSITION_COLUMN].nunique()),
    "test_unique_compositions": int(test_dataset.df[COMPOSITION_COLUMN].nunique()),
}
with open(METRICS_PATH, "w") as f:
    json.dump(metrics_output, f, indent=4, default=str)
print("=" * 100)
print("TRAINING COMPLETE")
print("=" * 100)
print(f"Best checkpoint: {BEST_CHECKPOINT_PATH}")
print(f"Final model: {FINAL_MODEL_PATH}")
print(f"Training history: {HISTORY_PATH}")
print(f"Validation predictions: {VAL_PREDICTIONS_PATH}")
print(f"Test predictions: {TEST_PREDICTIONS_PATH}")
print(f"Metrics: {METRICS_PATH}")
print(f"Best epoch: {best_epoch}")
print(f"Best validation MAE: {best_val_mae:.6f} eV")
print(f"Test MAE: {test_metrics['mae']:.6f} eV")
print(f"Test RMSE: {test_metrics['rmse']:.6f} eV")
print(f"Test R^2: {test_metrics['r2']:.6f}")
