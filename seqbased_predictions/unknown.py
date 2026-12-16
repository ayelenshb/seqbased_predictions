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

from .alignment import ColumnMapping, map_to_msa_columns, ungapped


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
