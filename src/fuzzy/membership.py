# src/fuzzy/membership.py
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import yaml


# ---------- Basic membership functions ----------

@dataclass
class TriMF:
    a: float
    b: float
    c: float

    def __call__(self, x: np.ndarray | float) -> np.ndarray | float:
        x = np.asarray(x, dtype=np.float32)
        left = np.where((self.a < x) & (x <= self.b), (x - self.a) / (self.b - self.a + 1e-12), 0.0)
        right = np.where((self.b < x) & (x < self.c), (self.c - x) / (self.c - self.b + 1e-12), 0.0)
        peak = np.where(x == self.b, 1.0, 0.0)
        return (left + right + peak).astype(np.float32)


@dataclass
class TrapMF:
    a: float
    b: float
    c: float
    d: float

    def __call__(self, x: np.ndarray | float) -> np.ndarray | float:
        x = np.asarray(x, dtype=np.float32)
        up = np.where((self.a < x) & (x <= self.b), (x - self.a) / (self.b - self.a + 1e-12), 0.0)
        plateau = np.where((self.b < x) & (x <= self.c), 1.0, 0.0)
        down = np.where((self.c < x) & (x < self.d), (self.d - x) / (self.d - self.c + 1e-12), 0.0)
        return (up + plateau + down).astype(np.float32)


@dataclass
class GaussMF:
    c: float
    sigma: float

    def __call__(self, x: np.ndarray | float) -> np.ndarray | float:
        x = np.asarray(x, dtype=np.float32)
        return np.exp(-0.5 * ((x - self.c) / (self.sigma + 1e-12)) ** 2).astype(np.float32)


MF_REGISTRY = {
    "tri": TriMF,
    "trap": TrapMF,
    "gauss": GaussMF,
}


# ---------- Fuzzy variable ----------

@dataclass
class FuzzySet:
    name: str
    mf: Any  # TriMF | TrapMF | GaussMF

    def degree(self, x: np.ndarray | float) -> np.ndarray | float:
        return self.mf(x)


@dataclass
class FuzzyVariable:
    name: str
    feature: str                   # feature column key (e.g., "ndvi_gr_mean")
    sets: Dict[str, FuzzySet]      # e.g., {"Low": FuzzySet(...), "High": ...}

    def fuzzify(self, feature_value: float | np.ndarray) -> Dict[str, np.ndarray | float]:
        return {set_name: fs.degree(feature_value) for set_name, fs in self.sets.items()}


# ---------- Config I/O ----------

def load_fuzzy_config(path: str | Path) -> Dict[str, FuzzyVariable]:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    variables: Dict[str, FuzzyVariable] = {}
    for var_name, var_body in cfg.get("variables", {}).items():
        feature = var_body["feature"]
        sets_spec = var_body["sets"]
        sets: Dict[str, FuzzySet] = {}
        for set_name, spec in sets_spec.items():
            mf_type = spec["type"].lower()
            params = spec["params"]
            if mf_type not in MF_REGISTRY:
                raise ValueError(f"Unknown MF type '{mf_type}' in {var_name}:{set_name}")
            mf_cls = MF_REGISTRY[mf_type]
            mf = mf_cls(*params) if isinstance(params, (list, tuple)) else mf_cls(**params)
            sets[set_name] = FuzzySet(name=set_name, mf=mf)
        variables[var_name] = FuzzyVariable(name=var_name, feature=feature, sets=sets)
    return variables


def save_fuzzy_config(path: str | Path, variables: Dict[str, FuzzyVariable]) -> None:
    cfg: Dict[str, Any] = {"variables": {}}
    for vname, var in variables.items():
        sets_cfg: Dict[str, Any] = {}
        for sname, fset in var.sets.items():
            mf = fset.mf
            if isinstance(mf, TriMF):
                sets_cfg[sname] = {"type": "tri", "params": [mf.a, mf.b, mf.c]}
            elif isinstance(mf, TrapMF):
                sets_cfg[sname] = {"type": "trap", "params": [mf.a, mf.b, mf.c, mf.d]}
            elif isinstance(mf, GaussMF):
                sets_cfg[sname] = {"type": "gauss", "params": [mf.c, mf.sigma]}
            else:
                raise TypeError(f"Unsupported MF for {vname}:{sname}")
        cfg["variables"][vname] = {"feature": var.feature, "sets": sets_cfg}

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


# ---------- Defaults tailored to EuroSAT features ----------

def default_variables() -> Dict[str, FuzzyVariable]:
    """
    Reasonable starting points for three variables used by rules:
      vegetation_level  -> based on ndvi_gr_mean in [-1, 1]
      water_presence    -> based on ndwi_gb_mean in [-1, 1]
      urban_texture     -> based on sobel_mean in [0, 1] (edge content proxy)

    You can refine these later using data histograms.
    """
    # Vegetation from NDVI-like (G-R)/(G+R)
    veg_sets = {
        "Low": FuzzySet("Low", TrapMF(-1.00, -0.20, 0.05, 0.20)),
        "Med": FuzzySet("Med", TriMF(-0.05, 0.15, 0.35)),
        "High": FuzzySet("High", TrapMF(0.25, 0.40, 1.00, 1.00)),
    }
    vegetation = FuzzyVariable(name="vegetation_level", feature="ndvi_gr_mean", sets=veg_sets)

    # Water from NDWI-like (G-B)/(G+B)
    wat_sets = {
        "Low": FuzzySet("Low", TrapMF(-1.00, -0.15, 0.05, 0.20)),
        "High": FuzzySet("High", TrapMF(0.10, 0.25, 1.00, 1.00)),
    }
    water = FuzzyVariable(name="water_presence", feature="ndwi_gb_mean", sets=wat_sets)

    # Urban from Sobel mean (edges/texture)
    urb_sets = {
        "Smooth": FuzzySet("Smooth", TrapMF(0.00, 0.05, 0.12, 0.20)),
        "Rough": FuzzySet("Rough", TrapMF(0.10, 0.18, 1.00, 1.00)),
    }
    urban = FuzzyVariable(name="urban_texture", feature="sobel_mean", sets=urb_sets)

    return {
        vegetation.name: vegetation,
        water.name: water,
        urban.name: urban,
    }


# ---------- Batch fuzzification utilities ----------

def fuzzify_row(row: pd.Series, variables: Dict[str, FuzzyVariable]) -> Dict[str, float]:
    """
    Given one feature row, compute membership degrees for all sets of all variables.
    Output keys: "<variable>.<set>"
    """
    out: Dict[str, float] = {}
    for vname, var in variables.items():
        if var.feature not in row:
            raise KeyError(f"Feature '{var.feature}' missing for variable '{vname}'")
        val = float(row[var.feature])
        degs = var.fuzzify(val)
        for sname, d in degs.items():
            out[f"{vname}.{sname}"] = float(d)
    return out


def fuzzify_csv(input_csv: str, output_csv: str, cfg_path: str | None = None) -> None:
    """
    Read a CSV of features (rows contain columns referenced by the config),
    append membership columns, and write a new CSV.
    """
    df = pd.read_csv(input_csv)
    variables = load_fuzzy_config(cfg_path) if cfg_path else default_variables()

    mem_rows: List[Dict[str, float]] = []
    for _, row in df.iterrows():
        mem_rows.append(fuzzify_row(row, variables))

    mem_df = pd.DataFrame(mem_rows)
    out_df = pd.concat([df, mem_df], axis=1)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)


# ---------- CLI ----------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Fuzzy membership utilities")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # write default config
    ap_def = sub.add_parser("write-default", help="Write a default fuzzy.yaml")
    ap_def.add_argument("--out", type=str, default="configs/fuzzy.yaml")

    # validate or apply on features CSV
    ap_fz = sub.add_parser("fuzzify", help="Append membership columns to a features CSV")
    ap_fz.add_argument("--features_csv", type=str, required=True)
    ap_fz.add_argument("--out_csv", type=str, required=True)
    ap_fz.add_argument("--config", type=str, default=None, help="Path to fuzzy.yaml (optional)")

    return ap


def main():
    args = build_argparser().parse_args()
    if args.cmd == "write-default":
        vars_ = default_variables()
        save_fuzzy_config(args.out, vars_)
        print(f"Wrote default fuzzy config to {args.out}")
    elif args.cmd == "fuzzify":
        fuzzify_csv(args.features_csv, args.out_csv, args.config)
        print(f"Wrote fuzzified CSV to {args.out_csv}")


if __name__ == "__main__":
    main()
