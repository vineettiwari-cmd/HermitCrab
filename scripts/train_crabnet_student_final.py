import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
import json
import random
import time
import platform
import sys
import threading
import subprocess
import re
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pymatgen.core import Composition
torch.set_num_threads(4)
torch.set_num_interop_threads(2)

BASE_DIR = str(__import__('pathlib').Path(__file__).resolve().parents[1]) + "/"
SPLITS_DIR = os.path.join(BASE_DIR, "data", "splits")
MODEL_DIR = os.path.join(BASE_DIR, "models", "crabnet_student")
os.makedirs(MODEL_DIR, exist_ok=True)

TRAIN_FILE = os.path.join(SPLITS_DIR, "student_train.csv")
VAL_FILE = os.path.join(SPLITS_DIR, "student_val.csv")
TEST_FILE = os.path.join(SPLITS_DIR, "student_test.csv")

CHECKPOINT_PATH = os.path.join(MODEL_DIR, "crabnet_stageA_best.pt")
FINAL_MODEL_PATH = os.path.join(MODEL_DIR, "crabnet_stageA_final.pt")
HISTORY_PATH = os.path.join(MODEL_DIR, "crabnet_stageA_history.csv")
RUN_CONFIG_PATH = os.path.join(MODEL_DIR, "crabnet_stageA_config.json")
FINAL_RESULTS_PATH = os.path.join(MODEL_DIR, "crabnet_stageA_results.json")
PROPERTY_REGISTRY_PATH = os.path.join(MODEL_DIR, "crabnet_stageA_property_registry.json")
THERMAL_LOG_PATH = os.path.join(MODEL_DIR, "thermal_log_crabnet_stageA.csv")

RANDOM_SEED = 42
BATCH_SIZE = 256
NUM_EPOCHS = 120
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-6
PATIENCE = 15
GRADIENT_CLIP_NORM = 5.0
D_MODEL = 256
N_HEADS = 4
N_LAYERS = 4
FF_DIM = 512
DROPOUT = 0.1
NUM_WORKERS = 2
USE_AMP = True
HUBER_BETA = 1.0
MAX_ALLOWED_ELEMENT_COUNT = 32
TIER_LOSS_WEIGHTS = {0: 1.0, 1: 2.0, 2: 4.0}
BANDGAP_LOSS_WEIGHT = 1.0
AUXILIARY_LOSS_WEIGHT = 1.0

FORMULA_COLUMN = "formula_norm"
COMPOSITION_COLUMN = "composition_group_id"
TIER_COLUMN = "tier"
BANDGAP_COLUMN = "bandgap_value"
AUXILIARY_PROPERTIES = [
    "formation_energy",
    "e_above_hull",
    "Band_gap_HSE",
    "Band_gap_GGA",
]
PROPERTIES = [BANDGAP_COLUMN] + AUXILIARY_PROPERTIES

TIER_MAP = {
    "TIER_1": 0,
    "TIER1": 0,
    "TIER_1_LOW": 0,
    "TIER1_LOW": 0,
    "TIER_2": 1,
    "TIER2": 1,
    "TIER_2_MEDIUM": 1,
    "TIER2_MEDIUM": 1,
    "TIER_3": 2,
    "TIER3": 2,
    "TIER_3_HIGH": 2,
    "TIER3_HIGH": 2,
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

set_seed(RANDOM_SEED)

TEMP_PAUSE_THRESHOLD_C = 85.0
TEMP_RESUME_THRESHOLD_C = 75.0
TEMP_POLL_INTERVAL_SEC = 5.0
MAX_SAFE_TEMP_HARD_STOP_C = 95.0

class ThermalMonitor:
    def __init__(self):
        self._current_temp = None
        self._should_pause = threading.Event()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._log_rows = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._read_fn = self._select_temp_reader()

    def _select_temp_reader(self):
        try:
            import psutil
            temps = psutil.sensors_temperatures()
            if temps:
                preferred = [
                    key for key in temps
                    if "coretemp" in key.lower()
                    or "k10temp" in key.lower()
                    or "cpu" in key.lower()
                ]
                key = preferred[0] if preferred else list(temps.keys())[0]

                def read_psutil():
                    try:
                        entries = psutil.sensors_temperatures().get(key, [])
                        if not entries:
                            return None
                        package = [
                            entry for entry in entries
                            if entry.label and "package" in entry.label.lower()
                        ]
                        chosen = package[0] if package else entries[0]
                        return float(chosen.current)
                    except Exception:
                        return None

                print(f"[THERMAL] Using psutil sensor group: {key}")
                return read_psutil
        except Exception:
            pass

        def read_sensors_cli():
            try:
                output = subprocess.run(
                    ["sensors"],
                    capture_output=True,
                    text=True,
                    timeout=2,
                ).stdout
                matches = re.findall(
                    r"Package id 0:\s*\+?([\d.]+)",
                    output,
                )
                if not matches:
                    matches = re.findall(
                        r"Tctl:\s*\+?([\d.]+)",
                        output,
                    )
                if matches:
                    return float(matches[0])
            except Exception:
                pass
            return None

        try:
            subprocess.run(
                ["sensors"],
                capture_output=True,
                timeout=2,
            )
            print("[THERMAL] Using sensors CLI")
            return read_sensors_cli
        except Exception:
            pass

        def read_sysfs():
            try:
                for zone in sorted(os.listdir("/sys/class/thermal")):
                    temp_path = os.path.join(
                        "/sys/class/thermal",
                        zone,
                        "temp",
                    )
                    if os.path.exists(temp_path):
                        with open(temp_path) as file:
                            return int(file.read().strip()) / 1000.0
            except Exception:
                pass
            return None

        if os.path.isdir("/sys/class/thermal"):
            print("[THERMAL] Using sysfs fallback")
            return read_sysfs

        print("[THERMAL] WARNING: no temperature source found")
        return lambda: None

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)
        if self._log_rows:
            pd.DataFrame(self._log_rows).to_csv(
                THERMAL_LOG_PATH,
                index=False,
            )

    def _run(self):
        while not self._stop.is_set():
            temperature = self._read_fn()
            with self._lock:
                self._current_temp = temperature

            if temperature is not None:
                self._log_rows.append({
                    "timestamp": datetime.now().isoformat(),
                    "cpu_temp_c": temperature,
                    "paused": self._should_pause.is_set(),
                })

                if (
                    temperature >= TEMP_PAUSE_THRESHOLD_C
                    and not self._should_pause.is_set()
                ):
                    self._should_pause.set()
                    print(
                        f"\n[THERMAL] {temperature:.1f}C -- pausing\n"
                    )

                elif (
                    temperature <= TEMP_RESUME_THRESHOLD_C
                    and self._should_pause.is_set()
                ):
                    self._should_pause.clear()
                    print(
                        f"\n[THERMAL] cooled to {temperature:.1f}C -- resuming\n"
                    )

            self._stop.wait(TEMP_POLL_INTERVAL_SEC)

    def get_temp(self):
        with self._lock:
            return self._current_temp

    def is_hard_stop(self):
        temperature = self.get_temp()
        return (
            temperature is not None
            and temperature >= MAX_SAFE_TEMP_HARD_STOP_C
        )

    def wait_if_hot(self):
        while (
            self._should_pause.is_set()
            and not self._stop.is_set()
        ):
            if self.is_hard_stop():
                raise RuntimeError(
                    f"[THERMAL] EMERGENCY "
                    f"{self.get_temp():.1f}C -- halting"
                )
            time.sleep(1.0)

THERMAL = ThermalMonitor()

ELEMENT_LIST = [
    "H","He","Li","Be","B","C","N","O","F","Ne",
    "Na","Mg","Al","Si","P","S","Cl","Ar","K","Ca",
    "Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn",
    "Ga","Ge","As","Se","Br","Kr","Rb","Sr","Y","Zr",
    "Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd","In","Sn",
    "Sb","Te","I","Xe","Cs","Ba","La","Ce","Pr","Nd",
    "Pm","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb",
    "Lu","Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg",
    "Tl","Pb","Bi","Po","At","Rn","Fr","Ra","Ac","Th",
    "Pa","U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm",
    "Md","No","Lr","Rf","Db","Sg","Bh","Hs","Mt","Ds",
    "Rg","Cn","Nh","Fl","Mc","Lv","Ts","Og",
]

ELEMENT_TO_IDX = {
    element: index + 1
    for index, element in enumerate(ELEMENT_LIST)
}

PAD_IDX = 0
VOCAB_SIZE = len(ELEMENT_LIST) + 1

def validate_schema(df, dataset_name):
    required_columns = [
        FORMULA_COLUMN,
        COMPOSITION_COLUMN,
        TIER_COLUMN,
        BANDGAP_COLUMN,
    ] + AUXILIARY_PROPERTIES

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{dataset_name} is missing required columns: {missing}"
        )

    print(f"{dataset_name} schema validation: PASS")

def audit_properties(train_df):
    registry = []

    for property_name in PROPERTIES:
        values = pd.to_numeric(
            train_df[property_name],
            errors="coerce",
        )
        valid = values.dropna()

        registry.append({
            "property": property_name,
            "role": (
                "primary_bandgap"
                if property_name == BANDGAP_COLUMN
                else "auxiliary_physical_property"
            ),
            "train_non_null": int(valid.shape[0]),
            "train_coverage": float(
                valid.shape[0] / len(train_df)
            ),
            "train_unique_values": int(valid.nunique()),
            "train_mean": (
                float(valid.mean())
                if len(valid)
                else None
            ),
            "train_std": (
                float(valid.std(ddof=0))
                if len(valid)
                else None
            ),
            "train_min": (
                float(valid.min())
                if len(valid)
                else None
            ),
            "train_max": (
                float(valid.max())
                if len(valid)
                else None
            ),
        })

    return registry

def compute_property_stats(train_df):
    stats = {}

    for property_name in PROPERTIES:
        values = pd.to_numeric(
            train_df[property_name],
            errors="coerce",
        ).to_numpy(dtype=np.float64)

        valid = values[np.isfinite(values)]

        if len(valid) == 0:
            raise ValueError(
                f"No valid training values for {property_name}"
            )

        mean = float(np.mean(valid))
        std = float(np.std(valid))

        if std < 1e-8:
            raise ValueError(
                f"Near-zero training standard deviation "
                f"for {property_name}"
            )

        stats[property_name] = {
            "mean": mean,
            "std": std,
            "n": int(len(valid)),
        }

    return stats

def count_elements_in_formula(formula):
    composition = Composition(str(formula))
    return len(
        composition.fractional_composition.as_dict()
    )

def determine_max_elements(csv_files):
    maximum = 0
    parse_failures = 0

    for csv_file in csv_files:
        formulas = pd.read_csv(
            csv_file,
            usecols=[FORMULA_COLUMN],
            low_memory=False,
        )[FORMULA_COLUMN]

        for formula in formulas:
            try:
                maximum = max(
                    maximum,
                    count_elements_in_formula(formula),
                )
            except Exception:
                parse_failures += 1

    print(
        f"Maximum distinct elements in any "
        f"parseable composition: {maximum}"
    )
    print(
        f"Composition parse failures during scan: "
        f"{parse_failures}"
    )

    if maximum > MAX_ALLOWED_ELEMENT_COUNT:
        raise RuntimeError(
            f"Dataset contains compositions with "
            f"{maximum} elements, exceeding "
            f"MAX_ALLOWED_ELEMENT_COUNT="
            f"{MAX_ALLOWED_ELEMENT_COUNT}. "
            f"Increase the limit explicitly. "
            f"Silent truncation is prohibited."
        )

    return maximum

def formula_to_element_fraction(
    formula,
    max_elements,
):
    composition = Composition(str(formula))
    fraction_dict = (
        composition.fractional_composition.as_dict()
    )

    items = sorted(
        fraction_dict.items(),
        key=lambda item: item[0],
    )

    if len(items) > max_elements:
        raise RuntimeError(
            f"Composition contains {len(items)} "
            f"elements but max_elements={max_elements}. "
            f"Silent truncation is prohibited."
        )

    element_indices = np.zeros(
        max_elements,
        dtype=np.int64,
    )

    fractions = np.zeros(
        max_elements,
        dtype=np.float32,
    )

    mask = np.zeros(
        max_elements,
        dtype=bool,
    )

    for index, (element, fraction) in enumerate(items):
        if element not in ELEMENT_TO_IDX:
            raise ValueError(
                f"Unknown element: {element}"
            )

        element_indices[index] = (
            ELEMENT_TO_IDX[element]
        )

        fractions[index] = float(fraction)
        mask[index] = True

    return (
        element_indices,
        fractions,
        mask,
    )

class MultiPropertyCompositionDataset(Dataset):
    def __init__(
        self,
        csv_file,
        dataset_name,
        property_stats,
        max_elements,
    ):
        self.dataset_name = dataset_name
        self.property_stats = property_stats
        self.max_elements = max_elements

        print("=" * 100)
        print(f"LOADING {dataset_name.upper()}")
        print("=" * 100)

        df = pd.read_csv(
            csv_file,
            low_memory=False,
        )

        validate_schema(
            df,
            dataset_name,
        )

        df = df.dropna(
            subset=[
                FORMULA_COLUMN,
                COMPOSITION_COLUMN,
                TIER_COLUMN,
            ]
        ).copy()

        for property_name in PROPERTIES:
            df[property_name] = pd.to_numeric(
                df[property_name],
                errors="coerce",
            )

        target_matrix = df[
            PROPERTIES
        ].to_numpy(dtype=np.float32)

        target_mask = np.isfinite(
            target_matrix
        )

        keep_rows = target_mask.any(axis=1)

        rows_before_target_filter = len(df)

        df = df.loc[
            keep_rows
        ].copy()

        target_matrix = target_matrix[
            keep_rows
        ]

        target_mask = target_mask[
            keep_rows
        ]

        tier_values = df[
            TIER_COLUMN
        ].apply(
            lambda value: TIER_MAP.get(
                str(value).strip().upper(),
                -1,
            )
        ).to_numpy(dtype=np.int64)

        valid_bandgap_tier = (
            (tier_values >= 0)
            & (tier_values <= 2)
        )

        invalid_bandgap_rows = (
            target_mask[:, 0]
            & ~valid_bandgap_tier
        )

        if invalid_bandgap_rows.any():
            print(
                f"[{dataset_name}] "
                f"{int(invalid_bandgap_rows.sum()):,} "
                f"rows have a bandgap but invalid tier. "
                f"Bandgap supervision will be masked."
            )

            target_mask[
                invalid_bandgap_rows,
                0,
            ] = False

        normalized_targets = np.zeros_like(
            target_matrix,
            dtype=np.float32,
        )

        for property_index, property_name in enumerate(
            PROPERTIES
        ):
            mean = property_stats[
                property_name
            ]["mean"]

            std = property_stats[
                property_name
            ]["std"]

            valid = target_mask[
                :,
                property_index,
            ]

            normalized_targets[
                valid,
                property_index,
            ] = (
                (
                    target_matrix[
                        valid,
                        property_index,
                    ]
                    - mean
                )
                / std
            ).astype(np.float32)

        print(
            f"Rows before target filtering: "
            f"{rows_before_target_filter:,}"
        )

        print(
            f"Rows with >=1 usable target: "
            f"{len(df):,}"
        )

        print(
            f"Unique compositions: "
            f"{df[COMPOSITION_COLUMN].astype(str).nunique():,}"
        )

        print("Target coverage:")

        for property_index, property_name in enumerate(
            PROPERTIES
        ):
            print(
                f"  {property_name}: "
                f"{int(target_mask[:, property_index].sum()):,}"
                f"/{len(df):,}"
            )

        print(
            f"[{dataset_name}] "
            f"Precomputing composition parsing"
        )

        element_indices_list = []
        fractions_list = []
        masks_list = []
        valid_rows = []
        parse_failures = 0
        start_time = time.time()

        for index, formula in enumerate(
            df[FORMULA_COLUMN]
        ):
            try:
                (
                    element_indices,
                    fractions,
                    mask,
                ) = formula_to_element_fraction(
                    formula,
                    max_elements,
                )

                element_indices_list.append(
                    element_indices
                )

                fractions_list.append(
                    fractions
                )

                masks_list.append(
                    mask
                )

                valid_rows.append(
                    index
                )

            except Exception:
                parse_failures += 1

            if (
                (index + 1) % 100000 == 0
            ):
                print(
                    f"  parsed "
                    f"{index + 1:,}/{len(df):,}"
                )

        if not valid_rows:
            raise RuntimeError(
                f"No parseable compositions in "
                f"{dataset_name}"
            )

        self.df = df.iloc[
            valid_rows
        ].reset_index(drop=True)

        self.targets_raw = target_matrix[
            valid_rows
        ]

        self.targets_norm = normalized_targets[
            valid_rows
        ]

        self.target_mask = target_mask[
            valid_rows
        ]

        self.tiers = tier_values[
            valid_rows
        ]

        self.elem_idx = np.stack(
            element_indices_list
        )

        self.frac = np.stack(
            fractions_list
        )

        self.mask = np.stack(
            masks_list
        )

        print(
            f"Parse failures dropped: "
            f"{parse_failures:,}"
        )

        print(
            f"Final usable rows: "
            f"{len(self.df):,}"
        )

        print(
            f"Precompute time: "
            f"{time.time() - start_time:.1f}s"
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        return (
            torch.from_numpy(
                self.elem_idx[index]
            ).long(),
            torch.from_numpy(
                self.frac[index]
            ).float(),
            torch.from_numpy(
                self.mask[index]
            ).bool(),
            torch.from_numpy(
                self.targets_norm[index]
            ).float(),
            torch.from_numpy(
                self.targets_raw[index]
            ).float(),
            torch.from_numpy(
                self.target_mask[index]
            ).bool(),
            torch.tensor(
                int(self.tiers[index]),
                dtype=torch.long,
            ),
            str(
                self.df.iloc[index][
                    COMPOSITION_COLUMN
                ]
            ),
        )

def crabnet_collate(batch):
    return (
        torch.stack(
            [item[0] for item in batch]
        ),
        torch.stack(
            [item[1] for item in batch]
        ),
        torch.stack(
            [item[2] for item in batch]
        ),
        torch.stack(
            [item[3] for item in batch]
        ),
        torch.stack(
            [item[4] for item in batch]
        ),
        torch.stack(
            [item[5] for item in batch]
        ),
        torch.stack(
            [item[6] for item in batch]
        ),
        [item[7] for item in batch],
    )

class FractionalEncoding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model

    def forward(self, fractions):
        device = fractions.device

        position = (
            fractions.unsqueeze(-1)
            * 100.0
        )

        div_term = torch.exp(
            torch.arange(
                0,
                self.d_model,
                2,
                device=device,
            ).float()
            * (
                -np.log(10000.0)
                / self.d_model
            )
        )

        encoding = torch.zeros(
            fractions.shape[0],
            fractions.shape[1],
            self.d_model,
            device=device,
            dtype=fractions.dtype,
        )

        encoding[:, :, 0::2] = torch.sin(
            position * div_term
        )

        encoding[:, :, 1::2] = torch.cos(
            position * div_term
        )

        return encoding

class CrabNetEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.element_embedding = nn.Embedding(
            VOCAB_SIZE,
            D_MODEL,
            padding_idx=PAD_IDX,
        )

        self.fractional_encoding = (
            FractionalEncoding(
                D_MODEL
            )
        )

        encoder_layer = (
            nn.TransformerEncoderLayer(
                d_model=D_MODEL,
                nhead=N_HEADS,
                dim_feedforward=FF_DIM,
                dropout=DROPOUT,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
        )

        self.transformer = (
            nn.TransformerEncoder(
                encoder_layer,
                num_layers=N_LAYERS,
                enable_nested_tensor=False,
            )
        )

        self.pool_attention = nn.Linear(
            D_MODEL,
            1,
        )

        self.output_norm = nn.LayerNorm(
            D_MODEL
        )

    def forward(
        self,
        elem_idx,
        fractions,
        mask,
    ):
        x = self.element_embedding(
            elem_idx
        )

        x = (
            x
            + self.fractional_encoding(
                fractions
            )
        )

        padding_mask = ~mask

        encoded = self.transformer(
            x,
            src_key_padding_mask=padding_mask,
        )

        scores = self.pool_attention(
            encoded
        ).squeeze(-1)

        scores = scores.masked_fill(
            ~mask,
            float("-inf"),
        )

        attention = F.softmax(
            scores,
            dim=-1,
        ).unsqueeze(-1)

        z_comp = torch.sum(
            encoded * attention,
            dim=1,
        )

        return self.output_norm(
            z_comp
        )

class PredictionHead(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                D_MODEL,
                D_MODEL // 2,
            ),
            nn.GELU(),
            nn.Dropout(
                DROPOUT
            ),
            nn.Linear(
                D_MODEL // 2,
                64,
            ),
            nn.GELU(),
            nn.Linear(
                64,
                1,
            ),
        )

    def forward(self, z):
        return self.network(
            z
        ).squeeze(-1)

class CrabNetMultiPropertyStudent(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = (
            CrabNetEncoder()
        )

        self.bandgap_heads = (
            nn.ModuleList([
                PredictionHead(),
                PredictionHead(),
                PredictionHead(),
            ])
        )

        self.auxiliary_heads = (
            nn.ModuleDict({
                property_name: PredictionHead()
                for property_name
                in AUXILIARY_PROPERTIES
            })
        )

    def forward(
        self,
        elem_idx,
        fractions,
        mask,
    ):
        z_comp = self.encoder(
            elem_idx,
            fractions,
            mask,
        )

        bandgap_all = torch.stack(
            [
                head(z_comp)
                for head
                in self.bandgap_heads
            ],
            dim=1,
        )

        auxiliary_predictions = torch.stack(
            [
                self.auxiliary_heads[
                    property_name
                ](z_comp)
                for property_name
                in AUXILIARY_PROPERTIES
            ],
            dim=1,
        )

        return (
            z_comp,
            bandgap_all,
            auxiliary_predictions,
        )

    def select_bandgap_prediction(
        self,
        bandgap_all,
        tiers,
    ):
        safe_tiers = tiers.clamp(
            0,
            2,
        )

        return bandgap_all.gather(
            1,
            safe_tiers.unsqueeze(1),
        ).squeeze(1)

def normalized_weighted_huber(
    predictions,
    targets,
    tiers,
    valid_mask,
):
    if valid_mask.sum().item() == 0:
        return None

    valid_predictions = predictions[
        valid_mask
    ]

    valid_targets = targets[
        valid_mask
    ]

    valid_tiers = tiers[
        valid_mask
    ]

    per_sample = F.smooth_l1_loss(
        valid_predictions,
        valid_targets,
        beta=HUBER_BETA,
        reduction="none",
    )

    weights = torch.ones_like(
        per_sample
    )

    weights[
        valid_tiers == 0
    ] = TIER_LOSS_WEIGHTS[0]

    weights[
        valid_tiers == 1
    ] = TIER_LOSS_WEIGHTS[1]

    weights[
        valid_tiers == 2
    ] = TIER_LOSS_WEIGHTS[2]

    return (
        (per_sample * weights).sum()
        / weights.sum().clamp_min(
            1e-8
        )
    )

def masked_huber(
    predictions,
    targets,
    valid_mask,
):
    if valid_mask.sum().item() == 0:
        return None

    return F.smooth_l1_loss(
        predictions[
            valid_mask
        ],
        targets[
            valid_mask
        ],
        beta=HUBER_BETA,
        reduction="mean",
    )

def compute_total_loss(
    bandgap_prediction,
    auxiliary_predictions,
    normalized_targets,
    target_mask,
    tiers,
):
    losses = {}

    valid_bandgap = (
        target_mask[:, 0]
        & (tiers >= 0)
        & (tiers <= 2)
    )

    bandgap_loss = (
        normalized_weighted_huber(
            bandgap_prediction,
            normalized_targets[:, 0],
            tiers,
            valid_bandgap,
        )
    )

    if bandgap_loss is not None:
        losses["bandgap"] = (
            bandgap_loss
        )

    auxiliary_losses = []

    for auxiliary_index in range(
        auxiliary_predictions.shape[1]
    ):
        property_index = (
            auxiliary_index + 1
        )

        property_loss = masked_huber(
            auxiliary_predictions[
                :,
                auxiliary_index,
            ],
            normalized_targets[
                :,
                property_index,
            ],
            target_mask[
                :,
                property_index,
            ],
        )

        if property_loss is not None:
            property_name = (
                AUXILIARY_PROPERTIES[
                    auxiliary_index
                ]
            )

            losses[
                f"aux_{property_name}"
            ] = property_loss

            auxiliary_losses.append(
                property_loss
            )

    total_loss = None

    if bandgap_loss is not None:
        total_loss = (
            BANDGAP_LOSS_WEIGHT
            * bandgap_loss
        )

    if auxiliary_losses:
        auxiliary_mean = torch.stack(
            auxiliary_losses
        ).mean()

        if total_loss is None:
            total_loss = (
                AUXILIARY_LOSS_WEIGHT
                * auxiliary_mean
            )
        else:
            total_loss = (
                total_loss
                + AUXILIARY_LOSS_WEIGHT
                * auxiliary_mean
            )

    if total_loss is None:
        raise RuntimeError(
            "Batch contains no valid supervised targets"
        )

    return (
        total_loss,
        losses,
    )

def inverse_normalize(
    values,
    property_name,
    property_stats,
):
    return (
        values
        * property_stats[
            property_name
        ]["std"]
        + property_stats[
            property_name
        ]["mean"]
    )

def compute_metrics(
    predictions,
    targets,
):
    predictions = np.asarray(
        predictions,
        dtype=np.float64,
    )

    targets = np.asarray(
        targets,
        dtype=np.float64,
    )

    if len(targets) == 0:
        return None

    errors = predictions - targets

    mse = float(
        np.mean(errors ** 2)
    )

    rmse = float(
        np.sqrt(mse)
    )

    mae = float(
        np.mean(
            np.abs(errors)
        )
    )

    bias = float(
        np.mean(errors)
    )

    error_std = float(
        np.std(errors)
    )

    target_mean = float(
        np.mean(targets)
    )

    ss_res = float(
        np.sum(errors ** 2)
    )

    ss_tot = float(
        np.sum(
            (
                targets
                - target_mean
            ) ** 2
        )
    )

    r2 = (
        float(
            1.0
            - ss_res / ss_tot
        )
        if ss_tot > 0
        else float("nan")
    )

    if (
        len(targets) > 1
        and np.std(predictions) > 0
        and np.std(targets) > 0
    ):
        pearson = float(
            np.corrcoef(
                predictions,
                targets,
            )[0, 1]
        )
    else:
        pearson = float("nan")

    return {
        "n": int(
            len(targets)
        ),
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "bias": bias,
        "error_std": error_std,
        "r2": r2,
        "pearson_r": pearson,
    }

def format_duration(seconds):
    seconds = int(
        max(
            0,
            seconds,
        )
    )

    return (
        f"{seconds // 3600:02d}:"
        f"{(seconds % 3600) // 60:02d}:"
        f"{seconds % 60:02d}"
    )

def gpu_memory_string():
    if not torch.cuda.is_available():
        return "CPU"

    allocated = (
        torch.cuda.memory_allocated()
        / (1024 ** 3)
    )

    reserved = (
        torch.cuda.memory_reserved()
        / (1024 ** 3)
    )

    return (
        f"allocated={allocated:.2f}GiB "
        f"reserved={reserved:.2f}GiB"
    )

def cpu_temp_string():
    temperature = (
        THERMAL.get_temp()
    )

    return (
        f"{temperature:.1f}C"
        if temperature is not None
        else "n/a"
    )

def verify_split_integrity(
    train_dataset,
    val_dataset,
    test_dataset,
):
    train_ids = set(
        train_dataset.df[
            COMPOSITION_COLUMN
        ].astype(str)
    )

    val_ids = set(
        val_dataset.df[
            COMPOSITION_COLUMN
        ].astype(str)
    )

    test_ids = set(
        test_dataset.df[
            COMPOSITION_COLUMN
        ].astype(str)
    )

    train_val = (
        train_ids
        & val_ids
    )

    train_test = (
        train_ids
        & test_ids
    )

    val_test = (
        val_ids
        & test_ids
    )

    print("=" * 100)
    print(
        "COMPOSITION SPLIT INTEGRITY AUDIT"
    )
    print("=" * 100)

    print(
        f"Train unique compositions: "
        f"{len(train_ids):,}"
    )

    print(
        f"Validation unique compositions: "
        f"{len(val_ids):,}"
    )

    print(
        f"Test unique compositions: "
        f"{len(test_ids):,}"
    )

    print(
        f"Train/Validation overlap: "
        f"{len(train_val):,}"
    )

    print(
        f"Train/Test overlap: "
        f"{len(train_test):,}"
    )

    print(
        f"Validation/Test overlap: "
        f"{len(val_test):,}"
    )

    if (
        train_val
        or train_test
        or val_test
    ):
        raise RuntimeError(
            "COMPOSITION LEAKAGE DETECTED"
        )

    print(
        "RESULT: PASS -- ZERO COMPOSITION OVERLAP"
    )

def forward_predictions(
    model,
    elem_idx,
    fractions,
    mask,
    tiers,
):
    (
        z_comp,
        bandgap_all,
        auxiliary_predictions,
    ) = model(
        elem_idx,
        fractions,
        mask,
    )

    selected_bandgap = (
        model.select_bandgap_prediction(
            bandgap_all,
            tiers,
        )
    )

    return (
        z_comp,
        selected_bandgap,
        auxiliary_predictions,
    )

def train_one_epoch(
    model,
    loader,
    optimizer,
    scaler,
):
    model.train()

    epoch_start = time.time()

    total_loss = 0.0
    total_samples = 0

    for batch_index, batch in enumerate(
        loader,
        start=1,
    ):
        THERMAL.wait_if_hot()

        (
            elem_idx,
            fractions,
            mask,
            targets_norm,
            _,
            target_mask,
            tiers,
            _,
        ) = batch

        elem_idx = elem_idx.to(
            DEVICE,
            non_blocking=True,
        )

        fractions = fractions.to(
            DEVICE,
            non_blocking=True,
        )

        mask = mask.to(
            DEVICE,
            non_blocking=True,
        )

        targets_norm = targets_norm.to(
            DEVICE,
            non_blocking=True,
        )

        target_mask = target_mask.to(
            DEVICE,
            non_blocking=True,
        )

        tiers = tiers.to(
            DEVICE,
            non_blocking=True,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.cuda.amp.autocast(
            enabled=(
                USE_AMP
                and DEVICE.type == "cuda"
            ),
            dtype=torch.float16,
        ):
            (
                _,
                bandgap_prediction,
                auxiliary_predictions,
            ) = forward_predictions(
                model,
                elem_idx,
                fractions,
                mask,
                tiers,
            )

            (
                loss,
                _,
            ) = compute_total_loss(
                bandgap_prediction,
                auxiliary_predictions,
                targets_norm,
                target_mask,
                tiers,
            )

        scaler.scale(
            loss
        ).backward()

        scaler.unscale_(
            optimizer
        )

        grad_norm = (
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                GRADIENT_CLIP_NORM,
            )
        )

        scaler.step(
            optimizer
        )

        scaler.update()

        current_batch_size = (
            elem_idx.size(0)
        )

        total_loss += (
            loss.item()
            * current_batch_size
        )

        total_samples += (
            current_batch_size
        )

        if (
            batch_index % 200 == 0
            or batch_index == len(loader)
        ):
            elapsed = (
                time.time()
                - epoch_start
            )

            eta = (
                elapsed
                / batch_index
                * (
                    len(loader)
                    - batch_index
                )
            )

            print(
                f"Batch "
                f"{batch_index:5d}/"
                f"{len(loader):5d} | "
                f"Loss={loss.item():.6f} | "
                f"GradNorm={float(grad_norm):.4f} | "
                f"Elapsed={format_duration(elapsed)} | "
                f"ETA={format_duration(eta)} | "
                f"GPU={gpu_memory_string()} | "
                f"CPU={cpu_temp_string()}"
            )

    return {
        "loss": (
            total_loss
            / max(
                total_samples,
                1,
            )
        ),
        "duration": (
            time.time()
            - epoch_start
        ),
    }

@torch.no_grad()
def evaluate(
    model,
    loader,
    property_stats,
):
    model.eval()

    all_predictions = [
        []
        for _ in PROPERTIES
    ]

    all_targets = [
        []
        for _ in PROPERTIES
    ]

    bandgap_predictions_by_tier = {
        0: [],
        1: [],
        2: [],
    }

    bandgap_targets_by_tier = {
        0: [],
        1: [],
        2: [],
    }

    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        THERMAL.wait_if_hot()

        (
            elem_idx,
            fractions,
            mask,
            targets_norm,
            targets_raw,
            target_mask,
            tiers,
            _,
        ) = batch

        elem_idx = elem_idx.to(
            DEVICE,
            non_blocking=True,
        )

        fractions = fractions.to(
            DEVICE,
            non_blocking=True,
        )

        mask = mask.to(
            DEVICE,
            non_blocking=True,
        )

        targets_norm = targets_norm.to(
            DEVICE,
            non_blocking=True,
        )

        targets_raw = targets_raw.to(
            DEVICE,
            non_blocking=True,
        )

        target_mask = target_mask.to(
            DEVICE,
            non_blocking=True,
        )

        tiers = tiers.to(
            DEVICE,
            non_blocking=True,
        )

        with torch.cuda.amp.autocast(
            enabled=(
                USE_AMP
                and DEVICE.type == "cuda"
            ),
            dtype=torch.float16,
        ):
            (
                _,
                bandgap_prediction_norm,
                auxiliary_predictions_norm,
            ) = forward_predictions(
                model,
                elem_idx,
                fractions,
                mask,
                tiers,
            )

            (
                loss,
                _,
            ) = compute_total_loss(
                bandgap_prediction_norm,
                auxiliary_predictions_norm,
                targets_norm,
                target_mask,
                tiers,
            )

        predictions_norm = torch.cat(
            [
                bandgap_prediction_norm.unsqueeze(1),
                auxiliary_predictions_norm,
            ],
            dim=1,
        )

        current_batch_size = (
            elem_idx.size(0)
        )

        total_loss += (
            loss.item()
            * current_batch_size
        )

        total_samples += (
            current_batch_size
        )

        predictions_norm_np = (
            predictions_norm.float()
            .cpu()
            .numpy()
        )

        targets_raw_np = (
            targets_raw.float()
            .cpu()
            .numpy()
        )

        target_mask_np = (
            target_mask.cpu()
            .numpy()
            .astype(bool)
        )

        tiers_np = (
            tiers.cpu()
            .numpy()
        )

        for property_index, property_name in enumerate(
            PROPERTIES
        ):
            valid = target_mask_np[
                :,
                property_index,
            ]

            if not valid.any():
                continue

            prediction_raw = inverse_normalize(
                predictions_norm_np[
                    :,
                    property_index,
                ],
                property_name,
                property_stats,
            )

            target_raw = targets_raw_np[
                :,
                property_index,
            ]

            all_predictions[
                property_index
            ].append(
                prediction_raw[
                    valid
                ]
            )

            all_targets[
                property_index
            ].append(
                target_raw[
                    valid
                ]
            )

        valid_bandgap = (
            target_mask_np[:, 0]
            & (tiers_np >= 0)
            & (tiers_np <= 2)
        )

        if valid_bandgap.any():
            bandgap_prediction_raw = (
                inverse_normalize(
                    predictions_norm_np[:, 0],
                    BANDGAP_COLUMN,
                    property_stats,
                )
            )

            bandgap_target_raw = (
                targets_raw_np[:, 0]
            )

            for tier_index in range(3):
                tier_mask = (
                    valid_bandgap
                    & (
                        tiers_np
                        == tier_index
                    )
                )

                if tier_mask.any():
                    bandgap_predictions_by_tier[
                        tier_index
                    ].append(
                        bandgap_prediction_raw[
                            tier_mask
                        ]
                    )

                    bandgap_targets_by_tier[
                        tier_index
                    ].append(
                        bandgap_target_raw[
                            tier_mask
                        ]
                    )

    property_metrics = {}
    normalized_maes = []

    for property_index, property_name in enumerate(
        PROPERTIES
    ):
        if not all_predictions[
            property_index
        ]:
            continue

        predictions = np.concatenate(
            all_predictions[
                property_index
            ]
        )

        targets = np.concatenate(
            all_targets[
                property_index
            ]
        )

        metrics = compute_metrics(
            predictions,
            targets,
        )

        metrics[
            "normalized_mae"
        ] = (
            metrics["mae"]
            / property_stats[
                property_name
            ]["std"]
        )

        property_metrics[
            property_name
        ] = metrics

        normalized_maes.append(
            metrics[
                "normalized_mae"
            ]
        )

    tier_metrics = {}

    for tier_index in range(3):
        if not bandgap_predictions_by_tier[
            tier_index
        ]:
            continue

        predictions = np.concatenate(
            bandgap_predictions_by_tier[
                tier_index
            ]
        )

        targets = np.concatenate(
            bandgap_targets_by_tier[
                tier_index
            ]
        )

        tier_metrics[
            f"TIER_{tier_index + 1}"
        ] = compute_metrics(
            predictions,
            targets,
        )

    multi_property_score = (
        float(
            np.mean(
                normalized_maes
            )
        )
        if normalized_maes
        else float("inf")
    )

    return {
        "loss": (
            total_loss
            / max(
                total_samples,
                1,
            )
        ),
        "property_metrics": (
            property_metrics
        ),
        "tier_bandgap_metrics": (
            tier_metrics
        ),
        "normalized_multi_property_score": (
            multi_property_score
        ),
    }

def print_evaluation(
    title,
    evaluation,
):
    print(title)

    print(
        f"Loss: "
        f"{evaluation['loss']:.6f}"
    )

    print(
        f"Normalized multi-property score: "
        f"{evaluation['normalized_multi_property_score']:.6f}"
    )

    print("PROPERTY METRICS")

    for (
        property_name,
        metrics,
    ) in evaluation[
        "property_metrics"
    ].items():

        print(
            f"{property_name} | "
            f"N={metrics['n']:,} | "
            f"MAE={metrics['mae']:.6f} | "
            f"NormMAE={metrics['normalized_mae']:.6f} | "
            f"RMSE={metrics['rmse']:.6f} | "
            f"R2={metrics['r2']:.6f} | "
            f"Pearson={metrics['pearson_r']:.6f}"
        )

    print(
        "FIDELITY-SPECIFIC BANDGAP METRICS"
    )

    for (
        tier_name,
        metrics,
    ) in evaluation[
        "tier_bandgap_metrics"
    ].items():

        print(
            f"{tier_name} | "
            f"N={metrics['n']:,} | "
            f"MAE={metrics['mae']:.6f} | "
            f"RMSE={metrics['rmse']:.6f} | "
            f"R2={metrics['r2']:.6f} | "
            f"Pearson={metrics['pearson_r']:.6f}"
        )

def main():
    run_start = time.time()

    run_timestamp = (
        datetime.now().isoformat()
    )

    THERMAL.start()

    model = None

    try:
        print("=" * 100)
        print(
            "CRABNET STAGE-A MULTI-PROPERTY "
            "COMPOSITION PRETRAINING"
        )
        print("=" * 100)

        print(
            f"Timestamp: "
            f"{run_timestamp}"
        )

        print(
            f"Python: "
            f"{sys.version}"
        )

        print(
            f"Platform: "
            f"{platform.platform()}"
        )

        print(
            f"PyTorch: "
            f"{torch.__version__}"
        )

        print(
            f"Device: "
            f"{DEVICE}"
        )

        if torch.cuda.is_available():
            print(
                f"GPU: "
                f"{torch.cuda.get_device_name(0)}"
            )

            print(
                f"GPU memory: "
                f"{torch.cuda.get_device_properties(0).total_memory / (1024 ** 3):.2f} GiB"
            )

        for required_file in [
            TRAIN_FILE,
            VAL_FILE,
            TEST_FILE,
        ]:
            if not os.path.exists(
                required_file
            ):
                raise FileNotFoundError(
                    f"Missing split file: "
                    f"{required_file}"
                )

        train_schema_df = pd.read_csv(
            TRAIN_FILE,
            low_memory=False,
        )

        validate_schema(
            train_schema_df,
            "student_train",
        )

        property_stats = (
            compute_property_stats(
                train_schema_df
            )
        )

        registry = (
            audit_properties(
                train_schema_df
            )
        )

        print("=" * 100)
        print(
            "STAGE-A PROPERTY REGISTRY"
        )
        print("=" * 100)

        print(
            f"Composition input: "
            f"{FORMULA_COLUMN}"
        )

        print(
            f"Composition group: "
            f"{COMPOSITION_COLUMN}"
        )

        print(
            f"Fidelity tier: "
            f"{TIER_COLUMN}"
        )

        print(
            f"Primary bandgap target: "
            f"{BANDGAP_COLUMN}"
        )

        print(
            "Auxiliary physical-property targets:"
        )

        for property_name in (
            AUXILIARY_PROPERTIES
        ):
            print(
                f"  {property_name}"
            )

        print(
            "Explicitly excluded from targets: "
            "identifiers, database metadata, structural labels, "
            "n_atoms, spacegroup fields, ICSD numbers, "
            "source IDs, and sparse metadata columns."
        )

        with open(
            PROPERTY_REGISTRY_PATH,
            "w",
        ) as file:
            json.dump(
                {
                    "formula_column": (
                        FORMULA_COLUMN
                    ),
                    "composition_column": (
                        COMPOSITION_COLUMN
                    ),
                    "tier_column": (
                        TIER_COLUMN
                    ),
                    "bandgap_column": (
                        BANDGAP_COLUMN
                    ),
                    "auxiliary_properties": (
                        AUXILIARY_PROPERTIES
                    ),
                    "properties": (
                        PROPERTIES
                    ),
                    "train_normalization": (
                        property_stats
                    ),
                    "registry": (
                        registry
                    ),
                },
                file,
                indent=2,
            )

        max_elements = (
            determine_max_elements(
                [
                    TRAIN_FILE,
                    VAL_FILE,
                    TEST_FILE,
                ]
            )
        )

        train_dataset = (
            MultiPropertyCompositionDataset(
                TRAIN_FILE,
                "student_train",
                property_stats,
                max_elements,
            )
        )

        val_dataset = (
            MultiPropertyCompositionDataset(
                VAL_FILE,
                "student_val",
                property_stats,
                max_elements,
            )
        )

        test_dataset = (
            MultiPropertyCompositionDataset(
                TEST_FILE,
                "student_test",
                property_stats,
                max_elements,
            )
        )

        verify_split_integrity(
            train_dataset,
            val_dataset,
            test_dataset,
        )

        loader_kwargs = {
            "batch_size": BATCH_SIZE,
            "num_workers": NUM_WORKERS,
            "collate_fn": crabnet_collate,
            "pin_memory": (
                torch.cuda.is_available()
            ),
        }

        if NUM_WORKERS > 0:
            loader_kwargs[
                "persistent_workers"
            ] = True

        train_loader = DataLoader(
            train_dataset,
            shuffle=True,
            **loader_kwargs,
        )

        val_loader = DataLoader(
            val_dataset,
            shuffle=False,
            **loader_kwargs,
        )

        test_loader = DataLoader(
            test_dataset,
            shuffle=False,
            **loader_kwargs,
        )

        model = (
            CrabNetMultiPropertyStudent()
            .to(DEVICE)
        )

        trainable_parameters = sum(
            parameter.numel()
            for parameter
            in model.parameters()
            if parameter.requires_grad
        )

        print(
            f"Trainable parameters: "
            f"{trainable_parameters:,}"
        )

        optimizer = (
            torch.optim.AdamW(
                model.parameters(),
                lr=LEARNING_RATE,
                weight_decay=WEIGHT_DECAY,
            )
        )

        scheduler = (
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.5,
                patience=6,
            )
        )

        scaler = (
            torch.cuda.amp.GradScaler(
                enabled=(
                    USE_AMP
                    and DEVICE.type == "cuda"
                )
            )
        )

        run_config = {
            "stage": "Stage-A",
            "purpose": (
                "multi-property composition pretraining "
                "only; no teacher loading, no ALIGNN, "
                "no structure input, no distillation"
            ),
            "timestamp": (
                run_timestamp
            ),
            "train_file": (
                TRAIN_FILE
            ),
            "val_file": (
                VAL_FILE
            ),
            "test_file": (
                TEST_FILE
            ),
            "random_seed": (
                RANDOM_SEED
            ),
            "batch_size": (
                BATCH_SIZE
            ),
            "num_epochs": (
                NUM_EPOCHS
            ),
            "learning_rate": (
                LEARNING_RATE
            ),
            "weight_decay": (
                WEIGHT_DECAY
            ),
            "patience": (
                PATIENCE
            ),
            "gradient_clip_norm": (
                GRADIENT_CLIP_NORM
            ),
            "d_model": (
                D_MODEL
            ),
            "n_heads": (
                N_HEADS
            ),
            "n_layers": (
                N_LAYERS
            ),
            "ff_dim": (
                FF_DIM
            ),
            "dropout": (
                DROPOUT
            ),
            "max_elements_per_formula": (
                max_elements
            ),
            "formula_column": (
                FORMULA_COLUMN
            ),
            "composition_column": (
                COMPOSITION_COLUMN
            ),
            "tier_column": (
                TIER_COLUMN
            ),
            "bandgap_column": (
                BANDGAP_COLUMN
            ),
            "auxiliary_properties": (
                AUXILIARY_PROPERTIES
            ),
            "properties": (
                PROPERTIES
            ),
            "property_stats": (
                property_stats
            ),
            "tier_loss_weights": (
                TIER_LOSS_WEIGHTS
            ),
            "checkpoint_metric": (
                "normalized_multi_property_validation_score"
            ),
            "train_rows": (
                len(train_dataset)
            ),
            "val_rows": (
                len(val_dataset)
            ),
            "test_rows": (
                len(test_dataset)
            ),
            "train_unique_compositions": int(
                train_dataset.df[
                    COMPOSITION_COLUMN
                ].astype(str).nunique()
            ),
            "trainable_parameters": (
                trainable_parameters
            ),
        }

        with open(
            RUN_CONFIG_PATH,
            "w",
        ) as file:
            json.dump(
                run_config,
                file,
                indent=2,
            )

        best_validation_score = (
            float("inf")
        )

        epochs_without_improvement = 0
        history = []

        print("=" * 100)
        print(
            "STARTING STAGE-A PRETRAINING"
        )
        print("=" * 100)

        for epoch in range(
            1,
            NUM_EPOCHS + 1,
        ):
            epoch_start = (
                time.time()
            )

            print("=" * 100)

            print(
                f"EPOCH "
                f"{epoch}/{NUM_EPOCHS} | "
                f"CPU={cpu_temp_string()}"
            )

            print("=" * 100)

            train_result = (
                train_one_epoch(
                    model,
                    train_loader,
                    optimizer,
                    scaler,
                )
            )

            validation_result = (
                evaluate(
                    model,
                    val_loader,
                    property_stats,
                )
            )

            validation_score = (
                validation_result[
                    "normalized_multi_property_score"
                ]
            )

            scheduler.step(
                validation_score
            )

            learning_rate = (
                optimizer.param_groups[
                    0
                ]["lr"]
            )

            print(
                f"TRAIN LOSS: "
                f"{train_result['loss']:.6f} | "
                f"TIME="
                f"{format_duration(train_result['duration'])}"
            )

            print_evaluation(
                "VALIDATION",
                validation_result,
            )

            print(
                f"LR={learning_rate:.8f} | "
                f"EPOCH TIME="
                f"{format_duration(time.time() - epoch_start)} | "
                f"CPU={cpu_temp_string()}"
            )

            history_row = {
                "epoch": epoch,
                "train_loss": (
                    train_result["loss"]
                ),
                "val_loss": (
                    validation_result[
                        "loss"
                    ]
                ),
                "val_normalized_multi_property_score": (
                    validation_score
                ),
                "learning_rate": (
                    learning_rate
                ),
                "epoch_seconds": (
                    time.time()
                    - epoch_start
                ),
                "cpu_temp_c": (
                    THERMAL.get_temp()
                ),
            }

            for (
                property_name,
                metrics,
            ) in validation_result[
                "property_metrics"
            ].items():

                safe_name = re.sub(
                    r"[^a-zA-Z0-9_]+",
                    "_",
                    str(property_name),
                )

                history_row[
                    f"val_{safe_name}_mae"
                ] = metrics[
                    "mae"
                ]

                history_row[
                    f"val_{safe_name}_norm_mae"
                ] = metrics[
                    "normalized_mae"
                ]

                history_row[
                    f"val_{safe_name}_rmse"
                ] = metrics[
                    "rmse"
                ]

                history_row[
                    f"val_{safe_name}_r2"
                ] = metrics[
                    "r2"
                ]

            for (
                tier_name,
                metrics,
            ) in validation_result[
                "tier_bandgap_metrics"
            ].items():

                safe_name = (
                    tier_name.lower()
                )

                history_row[
                    f"val_{safe_name}_bandgap_mae"
                ] = metrics[
                    "mae"
                ]

                history_row[
                    f"val_{safe_name}_bandgap_rmse"
                ] = metrics[
                    "rmse"
                ]

                history_row[
                    f"val_{safe_name}_bandgap_r2"
                ] = metrics[
                    "r2"
                ]

            history.append(
                history_row
            )

            pd.DataFrame(
                history
            ).to_csv(
                HISTORY_PATH,
                index=False,
            )

            if (
                validation_score
                < best_validation_score
            ):
                best_validation_score = (
                    validation_score
                )

                epochs_without_improvement = 0

                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": (
                            model.state_dict()
                        ),
                        "optimizer_state_dict": (
                            optimizer.state_dict()
                        ),
                        "scheduler_state_dict": (
                            scheduler.state_dict()
                        ),
                        "best_validation_score": (
                            best_validation_score
                        ),
                        "run_config": (
                            run_config
                        ),
                    },
                    CHECKPOINT_PATH,
                )

                print(
                    f"NEW BEST CHECKPOINT | "
                    f"epoch={epoch} | "
                    f"normalized multi-property score="
                    f"{best_validation_score:.6f}"
                )

            else:
                epochs_without_improvement += 1

                print(
                    f"No improvement: "
                    f"{epochs_without_improvement}/"
                    f"{PATIENCE}"
                )

            if (
                epochs_without_improvement
                >= PATIENCE
            ):
                print(
                    "EARLY STOPPING"
                )
                break

        print("=" * 100)
        print(
            "LOADING BEST CHECKPOINT"
        )
        print("=" * 100)

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
        )

        model.load_state_dict(
            checkpoint[
                "model_state_dict"
            ]
        )

        print("=" * 100)
        print(
            "FINAL TRAIN EVALUATION"
        )
        print("=" * 100)

        final_train = (
            evaluate(
                model,
                train_loader,
                property_stats,
            )
        )

        print_evaluation(
            "FINAL TRAIN",
            final_train,
        )

        print("=" * 100)
        print(
            "FINAL VALIDATION EVALUATION"
        )
        print("=" * 100)

        final_val = (
            evaluate(
                model,
                val_loader,
                property_stats,
            )
        )

        print_evaluation(
            "FINAL VALIDATION",
            final_val,
        )

        print("=" * 100)
        print(
            "FINAL TEST EVALUATION"
        )
        print("=" * 100)

        final_test = (
            evaluate(
                model,
                test_loader,
                property_stats,
            )
        )

        print_evaluation(
            "FINAL TEST",
            final_test,
        )

        final_results = {
            "timestamp": (
                datetime.now().isoformat()
            ),
            "best_epoch": int(
                checkpoint[
                    "epoch"
                ]
            ),
            "best_validation_normalized_multi_property_score": float(
                checkpoint[
                    "best_validation_score"
                ]
            ),
            "properties": (
                PROPERTIES
            ),
            "train": (
                final_train
            ),
            "validation": (
                final_val
            ),
            "test": (
                final_test
            ),
            "total_runtime": (
                format_duration(
                    time.time()
                    - run_start
                )
            ),
        }

        with open(
            FINAL_RESULTS_PATH,
            "w",
        ) as file:
            json.dump(
                final_results,
                file,
                indent=2,
            )

        torch.save(
            {
                "model_state_dict": (
                    model.state_dict()
                ),
                "config": (
                    run_config
                ),
                "best_epoch": int(
                    checkpoint[
                        "epoch"
                    ]
                ),
                "best_validation_normalized_multi_property_score": float(
                    checkpoint[
                        "best_validation_score"
                    ]
                ),
                "property_stats": (
                    property_stats
                ),
                "properties": (
                    PROPERTIES
                ),
            },
            FINAL_MODEL_PATH,
        )

        print("=" * 100)
        print(
            "STAGE-A PRETRAINING COMPLETE"
        )
        print("=" * 100)

        print(
            f"Best epoch: "
            f"{checkpoint['epoch']}"
        )

        print(
            f"Best normalized multi-property "
            f"validation score: "
            f"{checkpoint['best_validation_score']:.6f}"
        )

        if (
            BANDGAP_COLUMN
            in final_test[
                "property_metrics"
            ]
        ):
            bandgap_metrics = (
                final_test[
                    "property_metrics"
                ][
                    BANDGAP_COLUMN
                ]
            )

            print(
                f"Final test bandgap MAE: "
                f"{bandgap_metrics['mae']:.6f}"
            )

            print(
                f"Final test bandgap R2: "
                f"{bandgap_metrics['r2']:.6f}"
            )

        print(
            "NEXT STAGE: load the pretrained "
            "composition encoder and perform "
            "teacher-student cross-modal alignment "
            "only on the corresponding paired "
            "student/teacher overlap partitions."
        )

    except RuntimeError as error:
        if (
            "[THERMAL]"
            in str(error)
        ):
            print(
                f"\n{error}\n"
            )

            if model is not None:
                emergency_path = (
                    CHECKPOINT_PATH.replace(
                        ".pt",
                        "_EMERGENCY.pt",
                    )
                )

                torch.save(
                    {
                        "model_state_dict": (
                            model.state_dict()
                        ),
                        "emergency_stop": True,
                        "reason": str(
                            error
                        ),
                    },
                    emergency_path,
                )

                print(
                    f"Emergency checkpoint saved: "
                    f"{emergency_path}"
                )

            sys.exit(1)

        raise

    finally:
        THERMAL.stop()

if __name__ == "__main__":
    main()
