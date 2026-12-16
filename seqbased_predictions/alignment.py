"""
Alignment of a single sequence (a structure chain, or an uncharacterized sequence) to the columns of
an existing MSA, without modifying the MSA.

The sequence is aligned pairwise (BLOSUM62) to one or more reference sequences of the MSA,
and each of its residues is assigned to the MSA column of the reference residue it is aligned to.
Residues aligned to gaps of the reference (insertions with respect to the MSA) have no column and
are left out.

With several references the best one decides: it fixes every column where it has a residue, and
the others only fill the columns where it has a gap, with residues it did not place. That way a
deletion in the best reference does not leave a hole, and a sequence that is already in the MSA
comes back to its own row untouched. A column where the references disagree is reported as a
conflict even though the best one decides it.

Alignment mode:
  "global"  aligns the whole sequences (with free_end_gaps=True the end gaps are not penalized).
            Suited for full-length sequences of the family, e.g. an uncharacterized sequence.
  "local"   aligns only the most similar region. Suited for structures, whose chains are often
            fragments or carry expression tags: in global mode a tag can end up aligned to unrelated
            MSA columns.
"""

from dataclasses import dataclass, field
from typing import List

import numpy as np
from Bio import Align
from Bio.Align import substitution_matrices

GAP_CHARS = "-."


def make_aligner(free_end_gaps=True, gap_open=-11, gap_extend=-1, matrix="BLOSUM62", mode="global"):
    """
    Protein aligner. gap_open is the score of the first position of a gap and gap_extend that of each
    following position. free_end_gaps=True does not penalize gaps at the ends (global mode only).
    """
    if mode not in ("global", "local"):
        raise ValueError("mode must be 'global' or 'local'")
    aligner = Align.PairwiseAligner()
    aligner.mode = mode
    aligner.substitution_matrix = substitution_matrices.load(matrix)
    aligner.open_gap_score = gap_open
    aligner.extend_gap_score = gap_extend
    if free_end_gaps and mode == "global":
        aligner.end_gap_score = 0.0
    return aligner


def align_pair(seq_a, seq_b, free_end_gaps=True, gap_open=-11, gap_extend=-1, mode="global", aligner=None):
    """
    Best alignment of seq_a and seq_b. mode="global" with free_end_gaps=False is global_align_blosum62
    of mapping.ipynb.
    """
    aligner = aligner or make_aligner(free_end_gaps, gap_open, gap_extend, mode=mode)
    return aligner.align(str(seq_a), str(seq_b))[0]


def residue_correspondence(alignment):
    """
    For each residue of the second sequence of `alignment`, the index of the residue of the first
    sequence aligned to it (-1 if it is aligned to a gap).
    """
    idx_a, idx_b = alignment.indices
    corr = np.full(len(alignment.sequences[1]), -1, dtype=np.int64)
    in_b = idx_b >= 0
    corr[idx_b[in_b]] = idx_a[in_b]
    return corr


def ungapped(seq):
    return "".join(c for c in str(seq).upper() if c not in GAP_CHARS)


def _row(msa_sequences, r):
    """Row r of the MSA as an array of characters (accepts strings, Seq/SeqRecord or the array of read_fasta)."""
    row = msa_sequences[r]
    if hasattr(row, "seq"):
        row = row.seq
    if not isinstance(row, np.ndarray):
        row = list(str(row).upper())
    return np.asarray(row)


@dataclass
class ColumnMapping:
    """
    Result of map_to_msa_columns.

    index         array of length L (MSA columns, 0-based): index of the residue of the sequence
                  assigned to each column, or -1 (gap in the sequence, or no reference with a residue there)
    references    MSA rows used as references, best first
    scores        alignment score of each reference
    identity      fraction of identical residues between the sequence and the best reference, over
                  the aligned positions
    conflicts     columns (1-based) where the references assign different residues: the best one
                  decides, but the alignment of that column is ambiguous
    uncovered     columns (1-based) where none of the references has a residue
    filled        how many columns were filled by a reference other than the best one
    """
    index: np.ndarray
    references: List[int]
    scores: List[float]
    identity: float
    conflicts: List[int] = field(default_factory=list)
    uncovered: List[int] = field(default_factory=list)
    filled: int = 0

    def column_to_residue(self):
        """{column (1-based): residue index (0-based)} for the columns with an assigned residue."""
        return {int(c) + 1: int(i) for c, i in enumerate(self.index) if i >= 0}

    def aligned_sequence(self, seq):
        """The sequence written on the MSA columns ('-' where it has no residue)."""
        seq = ungapped(seq)
        return "".join(seq[i] if i >= 0 else "-" for i in self.index)


def rank_references(seq, msa_sequences, aligner=None, free_end_gaps=True):
    """MSA rows sorted by alignment score with `seq` (best first), and their scores."""
    aligner = aligner or make_aligner(free_end_gaps)
    seq = ungapped(seq)
    scores = np.array([aligner.score(seq, ungapped("".join(_row(msa_sequences, r))))
                       for r in range(len(msa_sequences))], dtype=np.float64)
    order = sorted(range(len(scores)), key=lambda r: (-scores[r], r))
    return order, scores[order].tolist()


def map_to_msa_columns(seq, msa_sequences, n_references=1, references=None, mode="global", free_end_gaps=True,
                       gap_open=-11, gap_extend=-1):
    """
    Assigns each residue of `seq` (gaps are ignored) to a column of the MSA.

    msa_sequences   the aligned MSA sequences: a list of strings or the (n_seq, L) array of read_fasta
    n_references    how many of the most similar MSA sequences are used as references
    references      MSA rows to use instead (e.g. [0] to always use the first sequence)
    mode            "global" or "local" (see the module docstring)
    """
    aligner = make_aligner(free_end_gaps, gap_open, gap_extend, mode=mode)
    seq = ungapped(seq)
    if not seq:
        raise ValueError("The sequence to map is empty")
    if references is None:
        order, scores = rank_references(seq, msa_sequences, aligner)
        references, scores = order[:max(1, int(n_references))], scores[:max(1, int(n_references))]
    else:
        references = [int(r) for r in references]
        scores = [float(aligner.score(seq, ungapped("".join(_row(msa_sequences, r))))) for r in references]

    L = len(_row(msa_sequences, references[0]))
    votes = [[] for _ in range(L)]      # per column: (reference, residue index) of each reference with a residue
    identity = np.nan
    for k, r in enumerate(references):
        row = _row(msa_sequences, r)
        if len(row) != L:
            raise ValueError("The MSA sequences do not all have the same length")
        cols = np.flatnonzero(~np.isin(row, list(GAP_CHARS)))
        ref = "".join(row[cols]).upper()
        aln = align_pair(seq, ref, aligner=aligner)
        corr = residue_correspondence(aln)        # residue of `seq` aligned to each residue of the reference
        for c, i in zip(cols, corr):
            votes[c].append((k, int(i)))
        if k == 0:
            pairs = [(i, j) for j, i in enumerate(corr) if i >= 0]
            identity = (sum(seq[i] == ref[j] for i, j in pairs) / len(pairs)) if pairs else np.nan

    index = np.full(L, -1, dtype=np.int64)
    conflicts, uncovered = [], []
    # the best reference decides every column where it has a residue, including saying that the
    # sequence has nothing there (-1). A column is ambiguous when the references disagree.
    for c, v in enumerate(votes):
        if not v:
            uncovered.append(c + 1)
            continue
        if len({i for _, i in v}) > 1:
            conflicts.append(c + 1)
        if v[0][0] == 0:
            index[c] = v[0][1]
    used = {int(i) for i in index if i >= 0}
    # the other references only fill the columns where the best one has a gap, with residues it did
    # not place. Without this the alignment would stop where the best reference has a deletion.
    filled = 0
    for c, v in enumerate(votes):
        if not v or v[0][0] == 0:
            continue
        for _, i in v:                  # in reference order: the best of them that has a free residue
            if i >= 0 and i not in used:
                index[c] = i
                used.add(i)
                filled += 1
                break
    return ColumnMapping(index, references, [float(s) for s in scores], float(identity),
                         sorted(set(conflicts)), uncovered, filled)
