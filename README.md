## Installation

```
pip install -r requirements.txt
```

## Usage

Open `seqbased_predictions.ipynb`, fill in the configuration cell and run the run cell.
The included example (`HIV_FPV.fasta`: HIV-1 protease variants with their percent inhibition by
fosamprenavir, FPV) runs from that notebook.

It can also be used from Python:

```python
from seqbased_predictions import Case, run_case
case = Case(fasta="alignments/HIV_FPV.fasta", name="HIV_FPV", phenotype="FPV-IP (%)",
            phenotype_index=-1, create_alphabet=True)
summary = run_case(case)
```

## Inputs

- **Alignment** in FASTA format. The phenotype goes in the ID of each sequence, separated by `_`
  (for example `>Human_0.8095`); `phenotype_index` indicates which field it is (`-1` = the last one).
- **Literature** (optional): list of positions in alignment numbering (1-based).

## `Case` options

| Option | Default | Description |
|---|---|---|
| `fasta`, `name`, `phenotype`, `phenotype_index` | (required) | alignment, case name, phenotype name and phenotype field (see above) |
| `create_alphabet` | `False` | if the case alphabet does not exist: `True` creates it, `False` stops the run. If it exists, it is used. |
| `alphabet` | `<results_dir>/<name>/alphabet_<name>.npz` | path to the alphabet |
| `literature` | `None` | literature positions |
| `max_gaps` | `0.5` | maximum fraction of gaps for a column to be used (all variants) |
| `seed` | `42` | case seed; all stages derive from it |
| `lambda_reg` | `1.0` | λ of the Monte Carlo regularization |
| `variants` | `SS, MC-SS, MC-E, AC-MC-SS, AC-MC-E` | also available: `E`, `AC-SS`, `AC-E` |
| `replicates`, `train_fraction` | `10`, `0.9` | training/validation replicates |
| `n_controls` | `100` | random position sets per variant |
| `n_permutations` | `0` | controls with permuted phenotypes (they repeat the selection; costly) |
| `alphabet_iterations`, `alphabet_alpha` | `1000`, `0.1` | alphabet Monte Carlo |
| `mcmc` | `{}` | options of the selection Monte Carlo (see `seqbased_predictions.mcmc.mcmc`) |
| `results_dir` | `results` | output folder |

## Variants

| Variant | Divergence between sequences | Selection |
|---|---|---|
| SS | identity | positions ranked by individual ρ, prefix with the highest cumulative ρ |
| MC-SS | identity | positions, Monte Carlo |
| MC-E | identity | position pairs (both differ), Monte Carlo |
| AC-MC-SS | alphabet | positions, Monte Carlo |
| AC-MC-E | alphabet | position pairs, Monte Carlo |

## Controls

For each variant (and for the literature), `n_controls` random position sets of the same size
are evaluated, drawn from the varying columns, with the same training/validation partitions. In
the pair variants each selected position is replaced by a random one, so that the number of
pairs, the number of distinct positions and the pair structure are preserved. The Monte Carlo
weights are randomly reassigned.

## Outputs (`<results_dir>/<name>/`)

| File | Contents |
|---|---|
| `summary.csv` | one row per variant: positions, % of the alignment, ρ, r² (mean ± SD over replicates), RMSE, control r², p-value and the selected positions (and, for pairs, the distinct positions) |
| `positions_<variant>.csv` | selected positions (or pairs), in alignment numbering, with their weight |
| `predictions_<variant>.csv` | observed and predicted value of each validation sequence, per replicate, for the method and each control |
| `controls_<variant>.csv` | positions and r² of each control |
| `individual_rho_SS.csv` | individual and cumulative ρ of each position (SS) |
| `obs_vs_pred_<variant>.png` | observed vs predicted, with the control regression lines |
| `cumulative_rho_SS.png`, `individual_rho_SS.png` | SS selection |
| `alphabet_<name>.npz` | case alphabet (group of each residue per sequence and column) |
| `config_used.json` | configuration, columns used, library versions and date |

r² is the square of Pearson's r between observed and predicted phenotypes (mean over
replicates); RMSE pools all predictions from all replicates.

## Predicting the phenotype of a sequence that is not in the alignment (optional)

`seqbased_predictions.unknown` predicts the phenotype of uncharacterized sequences with the
positions selected by each variant, using the whole alignment as the training set. It is the same
prediction the method makes for a validation sequence, with one difference: the sequence is not in
the alignment, so its divergence against every sequence of the MSA is computed on the fly.

```python
from seqbased_predictions.unknown import predict_unknown

predictions = predict_unknown(case, "unknowns.fasta")
```

The sequences need no phenotype and do not have to be aligned: each one is written on the columns
of the alignment with a pairwise alignment against its most similar MSA sequences, which never
modifies the MSA or its column numbering. Residues with no column (insertions with respect to the
alignment) are left out and counted.

| Option | Default | Description |
|---|---|---|
| `variants` | every variant of the run | which ones to predict with |
| `positions` | `"auto"` | `"auto"` uses the positions of the run when there is one and selects them now otherwise; `"results"` and `"compute"` force one or the other |
| `align` | `True` | `False` takes the sequences as already written on the columns of the MSA |
| `n_references` | `5` | MSA sequences used as references to align each one |
| `replicate_spread` | `True` | also predicts with the model of each replicate |
| `observed_from_id` | `False` | reads a phenotype from the ID of each sequence, to compare it against the predicted one |
| `out_dir` | the results folder of the case | where the two files below are written |

Positions selected in one run cannot be used with another configuration: the case is checked
against the `config_used.json` of the run, and the ρ rebuilt from the positions and weights has to
match the one the run reported. Both stop with an explicit message instead of giving a number that
looks fine.

### Outputs

| File | Contents |
|---|---|
| `unknown_predictions.csv` | one row per sequence and variant (see below) |
| `unknowns_aligned.fasta` | the sequences written on the columns of the alignment, to look at the alignment |

Besides the predicted phenotype, each row carries what says how much it can be trusted:
`replicates_mean` and `replicates_sd` (the same prediction made by the model of each replicate),
`cv_r2` (the r² that variant reached in the run), `min_divergence` (how far the sequence is from
the closest sequence of the alignment: a 0 means the selected positions do not tell it apart from
one of them), `outside_fitted_range`, `n_gapped_positions` and `n_unseen_positions` (selected
positions where the sequence has a gap, or a residue never seen in that column), and
`identity_best_reference`, `dropped_residues`, `conflicting_columns` and
`columns_without_reference`, which describe the alignment of that sequence.
