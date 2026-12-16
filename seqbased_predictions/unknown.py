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
from dataclasses import dataclass
from typing import List, Optional

from Bio import SeqIO

import numpy as np

from .alignment import ColumnMapping, map_to_msa_columns, ungapped
from .labels import labels_from_groups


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
