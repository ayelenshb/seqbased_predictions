"""
Mapping of MSA positions to the residues of a protein structure (PDB/mmCIF), and of the positions
selected by each variant of a run.

Typical use (one case):
    from seqbased_predictions.structure import download_structure, msa_to_pdb_map, map_case_selections
    path = download_structure("1wla")
    smap = msa_to_pdb_map("Mb_log.fasta", path, chain="A", n_references=5)
    selections = map_case_selections(smap.aln_to_pdb, "results", "MB")
    selections["AC-MC-E"]["pairs_pdb"]

Residue numbers are those of the structure file (author numbering). A residue with an insertion
code is written as a string, e.g. "27A"; all the others are integers.
"""
import gzip
import json
import math
import os
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from typing import Dict

import pandas as pd
from Bio.Data.PDBData import protein_letters_3to1, protein_letters_3to1_extended
from Bio.PDB import MMCIFParser, PDBParser

from .alignment import ColumnMapping, map_to_msa_columns
from .data import read_fasta
from .output import file_name

RCSB_URL = "https://files.rcsb.org/download/{pdb_id}.{ext}"

# protonation-state names used by molecular dynamics programs
_MD_NAMES = {"HSD": "H", "HSE": "H", "HSP": "H", "HID": "H", "HIE": "H", "HIP": "H",
             "CYX": "C", "CYM": "C", "ASH": "D", "GLH": "E", "LYN": "K"}


def _one_letter(name):
    return protein_letters_3to1.get(name) or _MD_NAMES.get(name) or protein_letters_3to1_extended.get(name, "X")


# --------------------------------------------------------------------------- structures
def download_structure(pdb_id, folder="pdb_files", fmt="pdb", overwrite=False):
    """
    Downloads a structure from RCSB and returns the path of the file. If the file is already in
    `folder` it is not downloaded again. fmt: "pdb" or "cif" (large structures only exist as mmCIF).
    """
    if fmt not in ("pdb", "cif"):
        raise ValueError("fmt must be 'pdb' or 'cif'")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{pdb_id}.{fmt}")
    if os.path.exists(path) and not overwrite:
        return path
    url = RCSB_URL.format(pdb_id=pdb_id, ext=fmt)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
    except urllib.error.HTTPError as e:
        hint = " (if the structure is large it may only exist as mmCIF: use fmt='cif')" if fmt == "pdb" else ""
        raise ValueError(f"Could not download {pdb_id} from {url}: HTTP {e.code}{hint}") from None
    except urllib.error.URLError as e:
        raise ValueError(f"Could not download {pdb_id} from {url}: {e.reason}") from None
    with open(path, "wb") as f:
        f.write(data)
    return path


def _residue_label(residue):
    _, number, icode = residue.id
    return int(number) if icode == " " else f"{number}{icode.strip()}"


def chain_sequence(path, chain, model=0, include_modified=True):
    """
    Sequence of a chain and the number (label) of each of its residues.

    model             model index (0 = the first one; NMR structures have several)
    include_modified  True: modified amino acids written as HETATM (e.g. MSE, selenomethionine) are
                      included as their parent amino acid; False: only standard residues (ATOM).
                      Unknown residues are written as 'X'.
    Returns (sequence, residue labels).
    """
    opener = gzip.open if str(path).endswith(".gz") else open
    is_cif = str(path).replace(".gz", "").endswith((".cif", ".mmcif"))
    parser = MMCIFParser(QUIET=True) if is_cif else PDBParser(QUIET=True)
    with opener(path, "rt") as handle:
        structure = parser.get_structure("structure", handle)
    models = list(structure)
    if not models:
        raise ValueError(f"{path} has no models")
    if not -len(models) <= model < len(models):
        raise ValueError(f"{path} has {len(models)} models; model={model} does not exist")
    m = models[model]
    if chain not in m:
        raise ValueError(f"{path} has no chain {chain!r}; available chains: {[c.id for c in m]}")
    letters, labels = [], []
    for residue in m[chain]:
        het = residue.id[0]
        name = residue.get_resname().upper()
        if het == " ":
            letters.append(_one_letter(name))
        elif include_modified and het.startswith("H_") and name in protein_letters_3to1_extended \
                and "CA" in residue:
            letters.append(protein_letters_3to1_extended[name])
        else:
            continue
        labels.append(_residue_label(residue))
    if not letters:
        raise ValueError(f"Chain {chain!r} of {path} has no amino acids")
    return "".join(letters), labels


# --------------------------------------------------------------------------- MSA -> structure
@dataclass
class StructureMapping:
    """
    aln_to_pdb   {MSA column (1-based): structure residue number}
    pdb_to_aln   the inverse dictionary
    chain_seq    sequence of the chain
    residues     number of each residue of the chain
    columns      ColumnMapping with the details of the alignment (references, identity, conflicts)
    """
    aln_to_pdb: Dict[int, object]
    pdb_to_aln: Dict[object, int]
    chain_seq: str
    residues: list
    columns: ColumnMapping

    def summary(self):
        c = self.columns
        return {"chain_length": len(self.chain_seq), "mapped_columns": len(self.aln_to_pdb),
                "references": c.references, "identity_best_reference": round(c.identity, 3),
                "conflicting_columns": len(c.conflicts), "columns_without_reference": len(c.uncovered)}

    def table(self):
        """One row per mapped MSA column: column, residue number and residue of the structure."""
        rows = [{"msa_column": col, "pdb_residue": self.residues[i], "pdb_aa": self.chain_seq[i]}
                for col, i in self.columns.column_to_residue().items()]
        return pd.DataFrame(rows)


def msa_to_pdb_map(msa, structure_path, chain, n_references=1, references=None, mode="local",
                   free_end_gaps=True, model=0, include_modified=True):
    """
    Maps the MSA columns to the residues of a chain of a structure.

    msa             path of the FASTA alignment, or the aligned sequences (list of strings / array)
    n_references    the chain is aligned to its n most similar MSA sequences (see alignment.py)
    references      MSA rows to use as references instead (e.g. [0])
    mode            "local" (default: tags and unrelated terminal segments of the chain stay unmapped)
                    or "global" (see alignment.py)

    The mapping of mapping.ipynb corresponds to references=[0], mode="global", free_end_gaps=False,
    include_modified=False (and model=-1, the last model, which only matters for NMR structures).
    """
    sequences = read_fasta(msa)[1] if isinstance(msa, (str, os.PathLike)) else msa
    seq, labels = chain_sequence(structure_path, chain, model=model, include_modified=include_modified)
    cols = map_to_msa_columns(seq, sequences, n_references=n_references, references=references, mode=mode,
                              free_end_gaps=free_end_gaps)
    aln_to_pdb = {col: labels[i] for col, i in cols.column_to_residue().items()}
    pdb_to_aln = {v: k for k, v in aln_to_pdb.items()}
    return StructureMapping(aln_to_pdb, pdb_to_aln, seq, labels, cols)


def positions_to_pdb(positions_aln, aln_to_pdb):
    """Translates MSA columns to structure residues. Returns (residues, columns without a residue)."""
    mapped, missing = [], []
    for p in positions_aln:
        r = aln_to_pdb.get(int(p))
        (missing if r is None else mapped).append(p if r is None else r)
    return mapped, missing


def convert_pairs_aln_to_pdb(epistasis_pairs_aln, aln_to_pdb, drop_missing=True):
    """
    epistasis_pairs_aln: list like [[i, j], [k, l], ...], MSA numbering (1-based)
    aln_to_pdb: dict from msa_to_pdb_map(...).aln_to_pdb

    Returns:
      pairs_pdb: list of [pdb_i, pdb_j]
      missing: list of original MSA pairs that could not be mapped
    """
    pairs_pdb = []
    missing = []
    for a, b in epistasis_pairs_aln:
        pa = aln_to_pdb.get(int(a))
        pb = aln_to_pdb.get(int(b))
        if pa is None or pb is None:
            missing.append([a, b])
            if not drop_missing:
                pairs_pdb.append([pa, pb])
            continue
        pairs_pdb.append([pa, pb])
    return pairs_pdb, missing


# --------------------------------------------------------------------------- selected positions
def read_selected_positions(results_dir, case_name, variant):
    """
    Positions selected by a variant in a run (<results_dir>/<case_name>/positions_<variant>.csv).
    Returns (distinct positions, pairs); pairs is None for the single-position variants.
    """
    path = os.path.join(results_dir, case_name, f"positions_{file_name(variant)}.csv")
    if not os.path.exists(path):
        raise ValueError(f"Not found: {path}")
    df = pd.read_csv(path)
    if "position" in df.columns:
        return sorted(int(p) for p in df["position"]), None
    pairs = [[int(a), int(b)] for a, b in zip(df["position_1"], df["position_2"])]
    return sorted({p for pair in pairs for p in pair}), pairs


def consensus(items_per_run, min_fraction):
    """
    Items (positions or pairs) present in at least `min_fraction` of the runs.
    items_per_run: one list per run. Pairs are compared regardless of order.
    """
    if not 0 <= min_fraction <= 1:
        raise ValueError("min_fraction must be between 0 and 1")
    norm = lambda x: tuple(sorted(x)) if isinstance(x, (list, tuple)) else x
    counts = Counter(i for run in items_per_run for i in {norm(x) for x in run})
    min_count = math.ceil(len(items_per_run) * min_fraction)
    kept = sorted(i for i, n in counts.items() if n >= min_count)
    return [list(i) if isinstance(i, tuple) else i for i in kept]


def _case_variants(results_dir, case_name):
    path = os.path.join(results_dir, case_name, "summary.csv")
    if not os.path.exists(path):
        raise ValueError(f"Not found: {path}")
    variants = pd.read_csv(path)["variant"].tolist()
    return [v for v in variants if not str(v).startswith("Literature")]


def _case_literature(results_dir, case_name):
    path = os.path.join(results_dir, case_name, "config_used.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)["case"].get("literature")


def map_case_selections(aln_to_pdb, results_dirs, case_name, variants=None, min_fraction=None,
                        include_literature=True):
    """
    Positions selected by each variant of a case, in MSA and in structure numbering.

    aln_to_pdb          dict from msa_to_pdb_map(...).aln_to_pdb
    results_dirs        a results folder, or a list of folders (runs of the same case, e.g. with
                        different seeds) to use consensus positions
    variants            variants to map; by default all those of the run (summary.csv)
    min_fraction        only with several folders: keep the positions (and pairs) selected in at least
                        that fraction of the runs. With a single folder the positions of that run are used.
    include_literature  adds the literature positions of the case (config_used.json) as "Literature"

    Returns {variant: {"positions_aln", "positions_pdb", "unmapped_positions",
                       "pairs_aln", "pairs_pdb", "unmapped_pairs", "n_runs"}}
    (the pair entries are None for the single-position variants).
    """
    dirs = [results_dirs] if isinstance(results_dirs, (str, os.PathLike)) else list(results_dirs)
    if not dirs:
        raise ValueError("results_dirs is empty")
    if len(dirs) > 1 and min_fraction is None:
        raise ValueError("With several results folders, give min_fraction (e.g. 0.5) to build the consensus")
    if len(dirs) == 1 and min_fraction is not None:
        raise ValueError("min_fraction needs several results folders (one per run)")
    variants = variants or _case_variants(dirs[0], case_name)

    out = {}
    for v in variants:
        runs = [read_selected_positions(d, case_name, v) for d in dirs]
        has_pairs = runs[0][1] is not None
        if len(dirs) == 1:
            positions, pairs = runs[0]
        elif has_pairs:
            pairs = consensus([r[1] for r in runs], min_fraction)
            positions = sorted({p for pair in pairs for p in pair})
        else:
            positions, pairs = consensus([r[0] for r in runs], min_fraction), None
        pos_pdb, pos_missing = positions_to_pdb(positions, aln_to_pdb)
        entry = {"positions_aln": positions, "positions_pdb": pos_pdb, "unmapped_positions": pos_missing,
                 "pairs_aln": pairs, "pairs_pdb": None, "unmapped_pairs": None, "n_runs": len(dirs)}
        if has_pairs:
            entry["pairs_pdb"], entry["unmapped_pairs"] = convert_pairs_aln_to_pdb(pairs, aln_to_pdb)
        out[v] = entry

    if include_literature:
        literature = _case_literature(dirs[0], case_name)
        if literature:
            pos_pdb, pos_missing = positions_to_pdb(sorted(literature), aln_to_pdb)
            out["Literature"] = {"positions_aln": sorted(literature), "positions_pdb": pos_pdb,
                                 "unmapped_positions": pos_missing, "pairs_aln": None, "pairs_pdb": None,
                                 "unmapped_pairs": None, "n_runs": 1}
    return out
