# src/fuzzy/infer.py
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import yaml

from .membership import (
    FuzzyVariable,
    FuzzySet,
    TriMF,
    TrapMF,
    GaussMF,
    load_fuzzy_config,
    default_variables,
    fuzzify_row,
)

CLASS_IDS = {"Vegetation": 0, "Water": 1, "Urban": 2}
CLASS_NAMES = ["Vegetation", "Water", "Urban"]


@dataclass
class Rule:
    antecedents: List[Tuple[str, str]]  # [(variable, set), ...] e.g., [("vegetation_level","High")]
    consequent: str                      # "Vegetation" | "Water" | "Urban"
    weight: float = 1.0                  # rule weight


def _parse_rules(cfg: Dict[str, Any]) -> List[Rule]:
    rules_cfg = cfg.get("rules", [])
    rules: List[Rule] = []
    for r in rules_cfg:
        if_keys = r.get("if", [])
        if isinstance(if_keys, str):
            if_keys = [if_keys]
        ants: List[Tuple[str, str]] = []
        for k in if_keys:
            # "vegetation_level.High" -> ("vegetation_level","High")
            if "." not in k:
                raise ValueError(f"Antecedent '{k}' must be 'variable.set'")
            v, s = k.split(".", 1)
            ants.append((v, s))
        cons = r["then"]
        w = float(r.get("weight", 1.0))
        if cons not in CLASS_IDS:
            raise ValueError(f"Unknown consequent '{cons}'. Allowed: {list(CLASS_IDS.keys())}")
        rules.append(Rule(ants, cons, w))
    return rules


def _default_rules() -> List[Rule]:
    return [
        # Water rules
        Rule([("water_presence", "High")], "Water", 1.0),
        Rule([("water_presence", "High"), ("vegetation_level", "Low")], "Water", 1.2),

        # Vegetation rules
        Rule([("vegetation_level", "High"), ("water_presence", "Low")], "Vegetation", 1.0),
        Rule([("vegetation_level", "Med"), ("urban_texture", "Smooth")], "Vegetation", 0.8),

        # Urban rules
        Rule([("urban_texture", "Rough"), ("vegetation_level", "Low")], "Urban", 1.0),
        Rule([("urban_texture", "Rough"), ("water_presence", "Low")], "Urban", 0.9),

        # Tie-breakers
        Rule([("vegetation_level", "Low"), ("water_presence", "Low")], "Urban", 0.6),
        Rule([("vegetation_level", "High")], "Vegetation", 0.5),
    ]


def _load_config_or_defaults(config_path: str | None) -> Tuple[Dict[str, FuzzyVariable], List[Rule], str]:
    if config_path and Path(config_path).exists():
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
        variables = load_fuzzy_config(config_path)
        rules = _parse_rules(cfg)
        op = cfg.get("and_operator", "min")
        return variables, rules, op
    # defaults
    variables = default_variables()
    rules = _default_rules()
    op = "min"
    return variables, rules, op


def _and_combine(values: List[float], operator: str = "min") -> float:
    if not values:
        return 0.0
    if operator == "prod":
        out = 1.0
        for v in values:
            out *= float(v)
        return float(out)
    # default "min"
    return float(min(values))


def infer_scores(
    row: pd.Series,
    variables: Dict[str, FuzzyVariable],
    rules: List[Rule],
    and_operator: str = "min",
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Returns:
      class_scores: aggregated rule activations per class (Mamdani MAX across rules)
      memberships: per-set degrees used (for inspection)
    """
    # Compute memberships for all variable.set pairs
    memberships = {}
    for vname, var in variables.items():
        if var.feature not in row:
            raise KeyError(f"Feature '{var.feature}' missing for variable '{vname}'")
        val = float(row[var.feature])
        for sname, deg in var.fuzzify(val).items():
            memberships[f"{vname}.{sname}"] = float(deg)

    # Aggregate rule activations
    class_scores = {name: 0.0 for name in CLASS_NAMES}
    for rule in rules:
        ants = []
        for vname, sname in rule.antecedents:
            key = f"{vname}.{sname}"
            ants.append(memberships.get(key, 0.0))
        fire = _and_combine(ants, and_operator) * rule.weight
        cls = rule.consequent
        class_scores[cls] = max(class_scores[cls], float(fire))  # MAX aggregation

    return class_scores, memberships


def predict_class(class_scores: Dict[str, float]) -> Tuple[int, str]:
    idx = int(np.argmax([class_scores[c] for c in CLASS_NAMES]))
    return idx, CLASS_NAMES[idx]


def infer_csv(
    features_csv: str,
    out_csv: str,
    config_path: str | None = None,
    and_operator_override: str | None = None,
) -> None:
    """
    Reads features CSV (must include columns referenced by config variables),
    writes CSV with class scores and prediction.
    """
    df = pd.read_csv(features_csv)
    variables, rules, op_cfg = _load_config_or_defaults(config_path)
    and_op = and_operator_override or op_cfg
    out_rows = []
    for _, row in df.iterrows():
        scores, _ = infer_scores(row, variables, rules, and_operator=and_op)
        cls_id, cls_name = predict_class(scores)
        out = dict(row)
        out["score_Vegetation"] = float(scores["Vegetation"])
        out["score_Water"] = float(scores["Water"])
        out["score_Urban"] = float(scores["Urban"])
        out["pred_class_id"] = cls_id
        out["pred_class_name"] = cls_name
        out_rows.append(out)

    out_df = pd.DataFrame(out_rows)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)


# -------------------------
# CLI
# -------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Fuzzy inference for EuroSAT 3-class labeling")
    ap.add_argument("--features_csv", type=str, required=True, help="CSV with feature columns")
    ap.add_argument("--out_csv", type=str, required=True, help="Where to save predictions CSV")
    ap.add_argument("--config", type=str, default=None, help="fuzzy.yaml (variables + rules)")
    ap.add_argument("--and_operator", type=str, default=None, choices=["min", "prod"], help="Override AND operator")
    return ap


def main():
    args = build_argparser().parse_args()
    infer_csv(
        features_csv=args.features_csv,
        out_csv=args.out_csv,
        config_path=args.config,
        and_operator_override=args.and_operator,
    )
    print(f"Wrote predictions to {args.out_csv}")


if __name__ == "__main__":
    main()
