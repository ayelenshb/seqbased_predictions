"""
Prediction of the phenotype of sequences that are not in the alignment.

The positions selected by a variant are columns of the alignment, so an uncharacterized sequence
first has to be written on those same columns. That is what this module does here: it reads the
sequences and aligns each one to the MSA with `alignment.map_to_msa_columns`, which does not
modify the MSA. Residues that have no column (insertions with respect to the alignment) are left
out and counted, because they cannot take part in a divergence.

    from seqbased_predictions.data import read_fasta
    from seqbased_predictions.unknown import align_to_msa

    _, msa = read_fasta("alignments/SPT4.fasta")
    unknowns = align_to_msa("unknowns.fasta", msa, phenotype_index=0)
    unknowns[0].aligned        # the sequence written on the columns of the MSA
    unknowns[0].diagnostics()  # how reliable that alignment is
"""
import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from Bio import SeqIO

from .alignment import ColumnMapping, map_to_msa_columns, ungapped
from .columns import vector_from_pairs
from .data import alphabet_data, identity_data, universe_columns
from .labels import labels_from_groups
from .output import file_name
from .prediction import fit_line, predict_sequence
from .stats import center_ranks, fast_spearman_from_centered_x
from .variants import singles_vector


def read_sequences(path):
    """
    IDs and sequences of a FASTA, without requiring them all to have the same length: sequences
    that are not aligned yet can differ from each other (`data.read_fasta` does require it,
    because what it reads is an alignment).
    """
    records = list(SeqIO.parse(path, "fasta"))
    if not records:
        raise ValueError(f"The FASTA {path} has no sequences")
    return [r.id for r in records], [str(r.seq).upper() for r in records]


def phenotype_from_id(seq_id, index):
    """
    Phenotype written in the ID (field `index` of the ID split by '_'), or None when it is not
    there. An uncharacterized sequence usually has no phenotype; when it does, it is only used to
    compare it against the predicted one.
    """
    if index is None:
        return None
    try:
        return float(seq_id.split("_")[index])
    except (ValueError, IndexError):
        return None


def msa_length(msa_sequences):
    """Number of columns of the alignment."""
    row = msa_sequences[0]
    return len(row.seq) if hasattr(row, "seq") else len(row)


@dataclass
class AlignedSequence:
    """
    One sequence written on the columns of the alignment.

    seq_id    its ID in the FASTA
    sequence  the sequence as it was read, without gaps
    aligned   the sequence on the columns of the MSA, with '-' where it has no residue
    observed  phenotype read from the ID, when it was there
    mapping   details of the alignment, or None when the sequence was already aligned
    """
    seq_id: str
    sequence: str
    aligned: str
    observed: Optional[float] = None
    mapping: Optional[ColumnMapping] = None

    @property
    def aligned_residues(self) -> int:
        return sum(c != "-" for c in self.aligned)

    @property
    def dropped_residues(self) -> int:
        """Residues with no column in the MSA: insertions with respect to the alignment."""
        return len(self.sequence) - self.aligned_residues

    def diagnostics(self) -> dict:
        """
        Numbers that say how reliable the alignment is. A low identity with the best reference,
        many dropped residues or many conflicting columns mean the sequence is far from the
        family, and the prediction has to be read with that in mind.
        """
        d = {"aligned_residues": self.aligned_residues, "dropped_residues": self.dropped_residues}
        if self.mapping is not None:
            d.update(identity_best_reference=self.mapping.identity,
                     n_references=len(self.mapping.references),
                     conflicting_columns=len(self.mapping.conflicts),
                     columns_without_reference=len(self.mapping.uncovered))
        return d


def align_to_msa(unknown_fasta, msa_sequences, align=True, n_references=5,
                 phenotype_index=None) -> List[AlignedSequence]:
    """
    Reads the sequences of `unknown_fasta` and writes each one on the columns of the MSA.

    msa_sequences    the aligned sequences of the MSA (what `data.read_fasta` returns)
    align            True aligns each sequence to the MSA; False takes them as already aligned and
                     only checks that they have as many positions as the alignment
    n_references     how many of the most similar MSA sequences are used as references

    Every sequence is aligned on its own, and the alignment of one never affects another or the MSA.
    Beware that aligning one sequence means aligning it against every sequence of the MSA to choose
    the references, so with a large alignment and many sequences this takes its time.
    """
    ids, sequences = read_sequences(unknown_fasta)
    L = msa_length(msa_sequences)
    out = []
    for seq_id, raw in zip(ids, sequences):
        clean = ungapped(raw)
        if not clean:
            raise ValueError(f"Sequence {seq_id!r} of {unknown_fasta} has no residues")
        if align:
            mapping = map_to_msa_columns(clean, msa_sequences, n_references=n_references, mode="global")
            aligned = mapping.aligned_sequence(clean)
        else:
            if len(raw) != L:
                raise ValueError(
                    f"Sequence {seq_id!r} of {unknown_fasta} has {len(raw)} positions and the alignment "
                    f"has {L}. Use align=True so that it is aligned to the MSA, or align it yourself "
                    "keeping the columns of the alignment.")
            mapping, aligned = None, raw
        out.append(AlignedSequence(seq_id, clean, aligned, phenotype_from_id(seq_id, phenotype_index), mapping))
    return out


def write_aligned_fasta(path, aligned_sequences, width=60):
    """Writes the sequences on the columns of the MSA, to be able to look at the alignment."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for a in aligned_sequences:
            f.write(f">{a.seq_id}\n")
            for i in range(0, len(a.aligned), width):
                f.write(a.aligned[i:i + width] + "\n")


# --------------------------------------------------------------------------- divergence
def sequence_labels(aligned, labels):
    """
    Group of each residue of a sequence written on the columns of the MSA, with -1 where the residue
    was not seen in that column (the groups of a column are built from the residues observed there).

    -1 is the label that makes a residue differ from every sequence of the alignment, including from
    another -1. No sequence of the MSA ever gets it.
    """
    if labels.groups is None:
        raise ValueError("The alphabet does not store the groups of each column, so a sequence that is "
                         "not in the alignment cannot be placed on it. Create the alphabet again.")
    if len(aligned) != labels.n_col:
        raise ValueError(f"The sequence has {len(aligned)} columns and the alphabet {labels.n_col}")
    groups_per_column = [str(g).split("|") for g in labels.groups]
    return labels_from_groups(np.array([list(aligned)]), groups_per_column)[0]


def column_indicators(aligned, msa_sequences, columns, encoding, labels=None):
    """
    (n_seq, n_columns) matrix of 0/1: 1 where the sequence differs from that sequence of the MSA.

    columns   columns of the alignment (1-based)
    encoding  "identity" (residues) or "alphabet" (groups of the case alphabet, which `labels` carries)

    It is the same rule with which the pair matrix of the MSA is built: by identity, two residues
    differ when they are not the same character, so a gap differs from any residue and matches
    another gap; by alphabet, they differ unless they have the same label and that label is valid.
    """
    cols = np.asarray(columns, dtype=np.int64) - 1
    if encoding == "identity":
        msa = np.asarray(msa_sequences)
        if msa.ndim == 1 or msa.dtype.kind != "U":
            msa = np.array([list(str(r.seq) if hasattr(r, "seq") else str(r)).copy() for r in msa_sequences])
        mine = np.array(list(aligned))[cols]
        return (msa[:, cols] != mine[None, :]).astype(np.uint8)
    if encoding == "alphabet":
        if labels is None:
            raise ValueError("The alphabet encoding needs the labels of the case (labels.load_labels)")
        mine = sequence_labels(aligned, labels)[cols]
        theirs = labels.labels[:, cols]
        return ((theirs != mine[None, :]) | (mine[None, :] == -1)).astype(np.uint8)
    raise ValueError(f"Unknown encoding: {encoding!r}")


def sequence_divergence(aligned, msa_sequences, selection, encoding, labels=None):
    """
    Divergence of a sequence against each sequence of the MSA, with a selection of positions.

    It is the same quantity that the method computes for every pair of the alignment, only that one
    of the two sequences is not in it: the weighted sum of the positions where they differ, or of
    the pairs of positions where they differ at both (epistasis).
    """
    columns = selection.positions
    indicators = column_indicators(aligned, msa_sequences, columns, encoding, labels)
    at = {c: k for k, c in enumerate(columns)}
    weights = np.asarray(selection.weights, dtype=np.float64)
    if selection.mode == "singles":
        chosen = indicators[:, [at[int(c)] for c in selection.items]]
    else:
        a = [at[int(p[0])] for p in selection.items]
        b = [at[int(p[1])] for p in selection.items]
        chosen = indicators[:, a] & indicators[:, b]
    return chosen.astype(np.float64) @ weights


def selection_warnings(aligned, msa_sequences, columns):
    """
    Selected columns where the sequence has a gap, and where it has a residue that was never seen in
    that column of the MSA. Both make the divergence of that column less meaningful: a gap may come
    from the alignment rather than from the sequence, and an unseen residue differs from the whole
    alignment by construction.
    """
    msa = np.asarray(msa_sequences)
    if msa.ndim == 1 or msa.dtype.kind != "U":
        msa = np.array([list(str(r.seq) if hasattr(r, "seq") else str(r)) for r in msa_sequences])
    gapped, unseen = [], []
    for c in columns:
        mine = aligned[int(c) - 1]
        if mine == "-":
            gapped.append(int(c))
        elif mine not in set(msa[:, int(c) - 1]):
            unseen.append(int(c))
    return gapped, unseen


# --------------------------------------------------------------------------- one model per variant
def msa_pair_data(case, encodings, verbose=True):
    """
    Reads the alignment of the case and builds the pair matrix of each encoding that is needed
    ("identity", "alphabet"). The alphabet is loaded, or created if the case allows it, exactly as
    a run does. Returns (ids, msa, phenotypes, {encoding: PairData}, labels or None).
    """
    from .run import _alphabet                      # same load-or-create as a run
    ids, msa, phen = case.validate()
    universe = universe_columns(msa, case.max_gaps)
    data, labels = {}, None
    if "identity" in encodings:
        data["identity"] = identity_data(ids, msa, phen, universe)
    if "alphabet" in encodings:
        labels = _alphabet(case, ids, msa, phen, verbose)[0]
        data["alphabet"] = alphabet_data(labels, universe, ids)
    return ids, msa, phen, data, labels


def msa_divergence(data, selection):
    """
    Divergence of every pair of the MSA with a selection, built exactly as the method builds it.
    Fails if a selected column is not in the data, which means they do not come from the same run.
    """
    at = {c: i for i, c in enumerate(data.col_list)}
    missing = sorted({int(c) for c in selection.positions} - set(at))
    if missing:
        raise ValueError(
            f"Columns {missing} of the selection of {selection.variant!r} are not in the alignment data "
            "(they were filtered out by gaps or they do not vary). The positions do not come from this "
            "alignment with this max_gaps.")
    if selection.mode == "singles":
        idx = np.array([at[int(c)] for c in selection.items], dtype=np.int64)
        return singles_vector(data.X, idx, selection.weights)
    idx = np.array([[at[int(a)], at[int(b)]] for a, b in selection.items], dtype=np.int64)
    return vector_from_pairs(data.X, idx, selection.weights)


@dataclass
class PhenotypeModel:
    """
    What is needed to predict the phenotype of one sequence with one variant: its positions and
    weights, and the line |ΔPh| = a·divergence + b fitted over all the pairs of the alignment.

    The model of each variant is independent and uses the pair matrix of its own encoding, so the
    encodings never get mixed. It is built once and then used for as many sequences as needed,
    which is also what the design of sequences will do.
    """
    variant: str
    encoding: str
    selection: object                 # SavedSelection
    data: object                      # PairData of its encoding
    msa_sequences: object
    phen: np.ndarray
    labels: object = None             # only for the alphabet encoding
    divergence: np.ndarray = None     # of every pair of the MSA, with this selection
    a: float = 0.0
    b: float = 0.0
    r: float = 0.0
    rho: float = np.nan               # recomputed from `divergence`
    replicate_lines: list = field(default_factory=list)   # (a, b, training sequences) of each replicate
    cv_r2: float = np.nan             # r² of the run, for reference

    @property
    def n_positions(self):
        return len(self.selection.positions)

    @property
    def n_pairs(self):
        return len(self.selection.items) if self.selection.mode == "pairs" else None

    def fit(self, train=None):
        """The line over every pair of the alignment, or only over the pairs within `train`."""
        if train is None:
            return fit_line(self.divergence, self.data.dif)
        inside = np.isin(self.data.iu, train) & np.isin(self.data.ju, train)
        return fit_line(self.divergence[inside], self.data.dif[inside])

    def phenotype(self, divergence, partners=None, line=None):
        """Phenotype of a sequence from its divergence against the MSA (or against `partners`)."""
        a, b = (self.a, self.b) if line is None else line[:2]
        if partners is None:
            return float(predict_sequence(divergence, a, b, self.phen))
        return float(predict_sequence(divergence[partners], a, b, self.phen[partners]))

    def predict(self, aligned):
        """
        Predicts the phenotype of a sequence written on the columns of the MSA, using the whole
        alignment as the training set, and repeats the prediction with the model of each replicate
        (which only ever saw its own 90 % of the sequences) to see how much the answer moves.
        """
        d = sequence_divergence(aligned, self.msa_sequences, self.selection, self.encoding, self.labels)
        replicates = [self.phenotype(d, partners=train, line=line) for line, train in self.replicate_lines]
        gapped, unseen = selection_warnings(aligned, self.msa_sequences, self.selection.positions)
        fitted = self.divergence
        return {"predicted_phenotype": self.phenotype(d),
                "replicates_mean": float(np.mean(replicates)) if replicates else np.nan,
                "replicates_sd": float(np.std(replicates)) if replicates else np.nan,
                "n_replicates": len(replicates),
                "min_divergence": float(d.min()), "max_divergence": float(d.max()),
                "outside_fitted_range": bool(d.max() > fitted.max() or d.min() < fitted.min()),
                "gapped_positions": gapped, "unseen_positions": unseen,
                "n_gapped_positions": len(gapped), "n_unseen_positions": len(unseen)}


def build_model(variant, encoding, selection, data, msa_sequences, phen, labels=None,
                partitions=(), expected_rho=None, cv_r2=np.nan, rho_tolerance=1e-9) -> PhenotypeModel:
    """
    Builds the model of one variant: rebuilds the divergence of the MSA with its positions and
    weights, fits the line over all the pairs and one line per replicate.

    expected_rho  the ρ the run reported for this variant. When it is given, the ρ recomputed here
                  has to match it: that is what says that the positions, the pairs and the weights
                  were read and paired correctly, and that the alignment is still the one of the run.
    """
    model = PhenotypeModel(variant, encoding, selection, data, msa_sequences, phen, labels,
                           divergence=msa_divergence(data, selection), cv_r2=float(cv_r2))
    xc, sx = center_ranks(data.dif)
    model.rho = float(fast_spearman_from_centered_x(xc, sx, model.divergence))
    if expected_rho is not None and not np.isnan(expected_rho):
        if abs(model.rho - float(expected_rho)) > rho_tolerance:
            raise ValueError(
                f"The ρ of {variant!r} rebuilt from positions_{file_name(variant)}.csv is {model.rho:.12f} "
                f"and the run reported {float(expected_rho):.12f}. The positions, the weights or the "
                "alignment are not the ones of that run.")
    model.a, model.b, model.r = model.fit()
    model.replicate_lines = [(model.fit(train), train) for train, _ in partitions]
    return model
