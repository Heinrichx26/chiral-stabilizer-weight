# Chiral Phases Exponentially Suppress the Low-Energy Weight of Stabilizer States

Supplemental data and code for the Letter by Yanhong Lu (Independent Researcher, Chengdu, Sichuan 610000, China), version 1.0.0.

The electronic energies and open-square bounds use one primitive cell. Honeycomb spin energies use one spin, and a honeycomb cell contains two spins. The torus momentum measure has mass one. The processor inputs are published aggregates. The Hubbard readout counts are simulations.

## Figure data

All named records below are in `results/energy`, with suffix `_full.json`. The figures and their editable vector originals are in `article/figures`. The standalone plotting program reads the saved records only.

| Figure | Record | Quantity plotted |
|---|---|---|
| Fig. 1(b) | `phase_comparison` | `paths` gives the exact free-band costs of the Chern and trivial bands against the common onsite rotation angle in degrees. `universal_floor` is the bound for every unit-Chern band at the same scales. `interaction` gives the repulsion bounds quoted in the text. |
| Fig. 2(b) | `spectral_weight` | `binomial_rates` gives the binomial large-deviation rate of the spin product state; the figure divides it by the squared deficit per spin. |
| Fig. 2(c) | `spectral_weight` | `honeycomb.finite_edge` gives the analytic weight bound below a cutoff 0.30 J per spin under the finite stabilizer threshold, on tori of even side 6 through 28. |
| Fig. S1 | `honeycomb_gap`, `experimental_magic` | Spin energy bounds at two exchange couplings and a 22-ion bond-sum measurement. `ion.allocation_free_lower` uses 300 independent observations per bond. `squares` contains the open-square certificates. |
| Fig. S2 | `projector_bands`, `geometry_resources`, `chern_constant` | Matching energy, full-projector floor, quantum-metric and Chern bounds for the square and honeycomb electron bands. |
| Fig. S3 | `hubbard_variation` | Bulk thermal gate floors over closed rectangles in interaction and temperature. |
| Fig. S4 | `thermal_natural_noise`, `covariance_distance` | Six-cell canonical covariances with simulated pilot and validation readout. |
| Fig. S5 | `range_comparison`, `short_range_certificate`, `coefficient_map` | (a) Slopes between adjacent gap ratios with the leading small-gap laws. (b) `electron_ceiling` versus maximum range and twice `universal_lower` in the electronic convention. |

Panels 1(a) and 2(a) are schematics drawn by the same program.

## Reproduce the figures

Use Python 3.11 with the versions in `requirements.txt`. From the repository root:

```text
python src/verify_release.py smoke
python src/verify_release.py full
python src/plot_figures.py smoke
python src/plot_figures.py full
```

`SHA256SUMS` covers every other file, so verify before regenerating numerical records. The reduced archive supports the smoke commands. The full archive contains seven PDFs with selectable text and seven SVGs with editable text. Colors in the honeycomb records are named by Pauli measurement axes. The extraction instructions and source hashes in `data/experimental/sources.md` identify the versioned PDFs underlying the published aggregates.

The bibliographic audit records Crossref or arXiv metadata for all 62 distinct works in the Letter and Supplemental Material. The two reference lists and `src/audit_bibliography.py` allow an optional online check. All figure verification works offline.

## Calculations and conventions

Run `python src/phase_comparison.py smoke` and then `python src/phase_comparison.py full` for the matched paths. The program compares two electronic Bloch matrices and all-mode Majorana matching in one occupation encoding. Rational moments, analytically bounded momentum sums, and variational inequalities give the thermodynamic repulsion bounds. Finite-torus calculations test the normalization separately. At U/J=2 the certified cost exceeds 0.30856 J/cell and implies more than 0.2057 expected T gates per cell at vanishing excess energy density.

For the spectral bound and the conjugate sectors, run `python src/spectral_weight.py smoke` and then `python src/spectral_weight.py full`. The full calculation checks 236 low-energy spectral cutoffs, nine transverse-field values in a three-qubit test, 578 label patterns in the square-band model, and the separately computed Chern numbers of the two sectors. The record also gives the square-parent weights and a two-qubit check of Pauli sampling after charge-conserving local circuit dressing. The figures display analytic probability bounds and a binomial large-deviation rate.

Run each calculation with `smoke`, then `full`. For the spin energies run `chiral_resources.py`, `spin_exchange.py`, then `honeycomb_gap.py`. The six-spin ring spectrum and bond algebra, the rational zero-field moment interval and the finite face packing together certify the open-square bounds. The chiral contribution uses the zero-flux dispersion of A. Kitaev, *Ann. Phys.* **321**, 2 (2006), Eq. (49), and three exact Fourier moments. Transverse-star anticommutation bounds the change in true cost at fixed exchange. A midpoint sum checks the sign and normalization independently of the rational inequalities. `hall_dressing.py` tests charge-preserving conjugation on all 1,080 three-qubit stabilizers. `experimental_magic.py` reconstructs the finite-patch witness from the published aggregates.

Electronic Fourier coefficients are in `data/energy/finite_coefficients_full.npz`, arrays `model_0` through `model_6`. Axes are component X/Y/Z and the two frequencies from −R to R; divide integers by 2²⁰ and multiply X and Z components by i with phase exp(i r·k). `band_coordinates` encloses continuous energy and derivative extrema. In `short_range_certificate`, dyadic `integer_parameters` specify the finite-range models and `electron_ceiling` includes triangulation and momentum enclosures. The two-copy charged realization doubles the Majorana energy excess at unchanged gap and velocities.

The six-cell thermal counts use the strict upper triangle in row-major order, all x Majoranas preceding y Majoranas. `thermal_natural_noise` supplies both independent batches; `covariance_distance` supplies the fixed witness and matching ceiling. `hubbard_variation.curves` distinguishes conservative energy upper bounds from quadrature estimates. The bulk interacting example at U/J=2, kBT/J=0.2 gives a quadratic energy upper bound −1.31209 J/cell and a preparation floor of 0.393349 T gates/cell. `hubbard_scan`, `hubbard_sizes` and `hubbard_flux_scan` contain the finite tori, temperatures, sectors and boundary twists. `projected_filling` concerns band population. `orbital_metric`, `kramers_check`, `entropy_witness`, `flux_bound` and `twist_energy` give additional geometry, type of symmetry, entropy, code-sector and energy-resolution tests.

To regenerate the costly electronic calculations, use the model definitions and sample designs included in `src` and `data`. Run `thermal_natural_noise.py` before `covariance_distance.py`. With the supplied `fixed_range_summary_full.json`, `short_range_certificate.py` verifies the explicit examples without repeating the parameter search. `gaussian_chern.py` supplies shared functions. Measurement provenance, proof hypotheses and file units are kept separate throughout.
