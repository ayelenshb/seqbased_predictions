"""Result files (CSV and JSON): how a run is written, and how it is read back."""
import datetime
import json
import os
import platform
import re
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd


def file_name(name):
    """Variant name usable in file names (e.g. 'Literature (alphabet)' -> 'Literature_alphabet')."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def columns_text(columns):
    if columns and isinstance(columns[0], (list, tuple)):
        return ";".join(f"{a}-{b}" for a, b in columns)
    return ";".join(str(c) for c in columns)


def write_positions(path, sel, data):
    weights = np.round(np.asarray(sel.weights, dtype=np.float64), 6)
    if sel.mode == "pairs":
        df = pd.DataFrame({"position_1": [a for a, _ in sel.columns], "position_2": [b for _, b in sel.columns],
                           "weight": weights})
    else:
        df = pd.DataFrame({"position": sel.columns, "weight": weights})
        if sel.individual_rho is not None:
            df["individual_rho"] = [sel.individual_rho[k] for k in sel.idx]
            df["rank"] = [sel.order.index(int(k)) + 1 for k in sel.idx]
    df.sort_values(list(df.columns[:1 if sel.mode == "singles" else 2]), inplace=True)
    df.to_csv(path, index=False)


def write_predictions(path, method_replicates, controls, data):
    rows = []
    def add(group, reps):
        for rep in reps:
            for s, o, p in zip(rep.val, rep.observed, rep.predicted):
                rows.append((group, rep.replicate, data.ids[s], o, p))
    add("method", method_replicates)
    for c in controls:
        add(f"control_{c.control}", c.replicates)
    pd.DataFrame(rows, columns=["set", "replicate", "sequence", "observed", "predicted"]).to_csv(path, index=False)


def write_controls(path, controls):
    pd.DataFrame([{"control": c.control, "positions": columns_text(c.columns), "r2_mean": c.r2_mean,
                   "r2_sd": c.r2_sd, "rmse": c.rmse, "slope": c.slope, "intercept": c.intercept}
                  for c in controls]).to_csv(path, index=False)


def write_individual_rho(path, sel, data):
    """Individual and cumulative ρ of each column (variants sorted by position)."""
    rank = {int(k): r + 1 for r, k in enumerate(sel.order)}
    df = pd.DataFrame({"position": data.col_list, "individual_rho": sel.individual_rho,
                       "rank": [rank[k] for k in range(data.npos)]})
    df["cumulative_rho"] = [sel.cumulative_rho[o - 1] for o in df["rank"]]
    df["selected"] = df["rank"] <= len(sel.idx)
    df.to_csv(path, index=False)


def versions():
    import Bio, matplotlib, numba, scipy
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "numba": numba.__version__, "biopython": Bio.__version__, "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__, "system": platform.platform()}


def write_config(path, case, extra):
    data = {"case": case.as_dict(), "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "versions": versions(), **extra}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


# --------------------------------------------------------------------------- reading a run back
@dataclass
class SavedSelection:
    """
    A selection read back from positions_<variant>.csv.

    variant  name of the variant, as in summary.csv
    mode     "singles" (positions) or "pairs" (position pairs)
    items    one entry per weight: a column of the alignment (singles) or a pair [a, b] (pairs)
    weights  weight of each item, in the same order

    `items` and `weights` go together and are what the divergence of a sequence is built from.
    `positions` is the set of distinct columns, which is what gets mapped to a structure.
    """
    variant: str
    mode: str
    items: list
    weights: np.ndarray

    @property
    def positions(self) -> List[int]:
        """Distinct columns of the alignment (1-based), sorted."""
        if self.mode == "singles":
            return sorted({int(c) for c in self.items})
        return sorted({int(c) for pair in self.items for c in pair})

    @property
    def pairs(self):
        """The pairs, or None for the single-position variants."""
        return self.items if self.mode == "pairs" else None


def read_selection(results_dir, case_name, variant) -> SavedSelection:
    """
    Reads back the selection of a variant of a run, with its weights
    (<results_dir>/<case_name>/positions_<variant>.csv).
    """
    path = os.path.join(results_dir, case_name, f"positions_{file_name(variant)}.csv")
    if not os.path.exists(path):
        raise ValueError(f"Not found: {path}")
    df = pd.read_csv(path)
    if "weight" not in df.columns:
        raise ValueError(f"{path} has no 'weight' column")
    weights = df["weight"].to_numpy(dtype=np.float64)
    if "position" in df.columns:
        return SavedSelection(variant, "singles", [int(p) for p in df["position"]], weights)
    if "position_1" in df.columns and "position_2" in df.columns:
        pairs = [[int(a), int(b)] for a, b in zip(df["position_1"], df["position_2"])]
        return SavedSelection(variant, "pairs", pairs, weights)
    raise ValueError(f"{path} has neither a 'position' column nor 'position_1'/'position_2'")


def read_selected_positions(results_dir, case_name, variant):
    """
    Positions selected by a variant in a run. Returns (distinct positions, pairs); pairs is None
    for the single-position variants. Use read_selection when the weights are needed too.
    """
    sel = read_selection(results_dir, case_name, variant)
    return sel.positions, sel.pairs


def read_summary(results_dir, case_name):
    """The summary.csv of a run (<results_dir>/<case_name>/summary.csv), one row per variant."""
    path = os.path.join(results_dir, case_name, "summary.csv")
    if not os.path.exists(path):
        raise ValueError(f"Not found: {path}")
    return pd.read_csv(path)


def read_run_config(results_dir, case_name):
    """The configuration a run was made with (<results_dir>/<case_name>/config_used.json)."""
    path = os.path.join(results_dir, case_name, "config_used.json")
    if not os.path.exists(path):
        raise ValueError(f"Not found: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)
