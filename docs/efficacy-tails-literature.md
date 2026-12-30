# Resistant-tail kinetics: literature notes

Working notes for the resistant-tail efficacy model on this branch. They collect
what the literature says about biphasic UV inactivation, so the default k2 and f
values for records that report no tail can be chosen from them, with a citation for each.

## Model and conventions

Biphasic survival: `S(D) = (1 - f) exp(-k1 D) + f exp(-k2 D)`.

- All k values below are **natural-log, cm²/mJ** (the units of the guv-calcs dataset).
- log10-based k values are multiplied by ln 10 = 2.303.
- Kowalski's Table 3.1 header says μW/cm², but its k values are in m²/J. To get cm²/mJ, multiply them by **10**.
- f is the resistant fraction. The tail emerges at roughly `-log10(f)` logs of inactivation.
- A tail hardly changes eACH-UV, CADR or t90. It changes the 99%, 99.9% and longer times.

Design rulings so far (see the illuminate memory note `project_efficacy_tail_model`):

- Every population has a tail. A record that reports no tail is censored: its experiment did not go deep enough to see one.
- Where a record measured k2, use that measured k2, not a ratio.
- Impute k2 and f only where no tail was measured. Use k2 ≈ 0.1·k1, with f set by category and medium.
- Imputed tails must not change the headline 222 nm results much, and the changelog must say plainly what changed.

## Tails already in the guv-calcs dataset

All four are aerosol viruses at 222 nm.

| Species | Source | k1 | k2 | f | k2/k1 |
|---|---|---|---|---|---|
| Human coronavirus | Welch 2022 | 12.4 | 1.6 | 0.31% | 0.129 |
| Human coronavirus | OSLUV reanalysis of Welch 2022 | 15.9 | 1.95 | 0.33% | 0.123 |
| Influenza | Buonanno 2024 | 20.06 | 2.3 | 6% | 0.115 |
| Murine norovirus | Buonanno 2024 | 2.36 | 0.35 | 8.5% | 0.148 |

Mean k2/k1 is 0.13.

## Kowalski 2009, *Ultraviolet Germicidal Irradiation Handbook*, Table 3.1 (two-stage rows)

Source: PMC7176239. All rows are 254 nm. W = water, S = surface. Values were converted ×10 from m²/J. Six rows were spot-checked against the source.

| Organism | Medium | k1 | k2 | f | k2/k1 |
|---|---|---|---|---|---|
| Adenovirus 2 | W | 0.0778 | 0.05 | 0.00014 | 0.64 |
| *B. anthracis* spores | S | 0.042 | 0.006 | 0.0016 | 0.14 |
| *B. subtilis* spores | W | 0.35 | 0.035 | 0.00003 | 0.10 |
| Coxsackievirus A9 | W | 0.16 | 0.125 | 0.0193 | 0.78 |
| Coxsackievirus B1 | W | 0.248 | 0.0881 | 0.262 | 0.36 |
| *E. coli* | S | 8.098 | 3.947 | 0.0826 | 0.49 |
| *E. coli* | W | 2.20 | 0.45 | 0.001 | 0.20 |
| *Fusarium* | W | 0.155 | 0.037 | 0.001 | 0.24 |
| HSV-1 | W | 0.80 | 0.13 | 0.004 | 0.16 |
| HSV-1 | W | 0.58 | 0.065 | 0.04 | 0.11 |
| Cytomegalovirus | W | 0.62 | 0.16 | 0.05 | 0.26 |
| *Legionella* | S | 4.5 | 1.4 | 0.001 | 0.31 |
| Phage D29 | W | 1.8 | 0.19 | 0.01 | 0.11 |
| *M. smegmatis* | W | 0.38 | 0.08 | 0.001 | 0.21 |
| *M. tuberculosis* | W | 0.40 | 0.115 | 0.003 | 0.29 |
| *Penicillium* | W | 0.17 | 0.05 | 0.004 | 0.29 |
| Poliovirus 1 | W | 0.365 | 0.125 | 0.003 | 0.34 |
| Reovirus | W | 0.14 | 0.043 | 0.08 | 0.31 |
| *Rhizopus* spores | S | 0.285 | 0.0203 | 0.08 | 0.07 |
| *S. aureus* | W | 1.5 | 0.07 | 0.0002 | 0.05 |
| *S. pyogenes* | S | 2.87 | 0.167 | 0.148 | 0.06 |

Across the 21 rows, k2/k1 has a median of 0.24 and ranges from 0.047 to 0.78. The f values span 3e-5 to 0.26; the median is about 0.003–0.004.

## Su et al. 2024, *Building and Environment* 267:112324

The paper compares Far-UVC (222 nm) with UVC (254 nm) on dried bacteria on surfaces.

- The paper fits two straight lines (a broken stick) to log10 survival. Its k values are log10 per mJ/cm²; we converted them ×2.303.
- We derived f from the break: `log10 f = -(k1 - k2)·D_break / ln10`, with k in natural-log units and D_break the breakpoint dose. The "Break (log10)" column is the log reduction at the breakpoint, about `k1·D_break / ln10`. Check: for MRSA on plastic at 222 nm, (0.83 - 0.105)·4.79 / 2.303 = 1.51, so f = 3.1%. This reproduces the paper's 32.80 mJ/cm² D99.9 for MRSA on plastic at 222 nm.
- The R² of the k2 fits ranges from 0.23 to 0.98.
- Cotton showed no tail, but it only reached about 1 log.
- None of these records are in the guv-calcs dataset yet. They are candidates to add.

| Species | Surface | nm | k1 | k2 | k2/k1 | Break (log10) | f |
|---|---|---|---|---|---|---|---|
| MRSA | plastic | 222 | 0.83 | 0.105 | 0.128 | 1.72 | 3.18% |
| MRSA | steel | 222 | 0.85 | 0.119 | 0.139 | 1.74 | 3.18% |
| *P. aeruginosa* | plastic | 222 | 0.86 | 0.047 | 0.055 | 1.38 | 5.02% |
| *P. aeruginosa* | steel | 222 | 0.88 | 0.035 | 0.039 | 1.80 | 1.88% |
| *K. pneumoniae* | plastic | 222 | 0.92 | 0.034 | 0.037 | 2.08 | 0.98% |
| *K. pneumoniae* | steel | 222 | 1.48 | 0.064 | 0.043 | 2.97 | 0.14% |
| MRSA | plastic | 254 | 2.22 | 0.191 | 0.086 | 2.99 | 0.19% |
| MRSA | steel | 254 | 1.83 | 0.090 | 0.049 | 3.16 | 0.10% |
| *P. aeruginosa* | plastic | 254 | 0.69 | 0.063 | 0.091 | 0.98 | 12.89% |
| *P. aeruginosa* | steel | 254 | 1.56 | 0.137 | 0.087 | 2.47 | 0.55% |
| *K. pneumoniae* | plastic | 254 | 1.44 | 0.073 | 0.051 | 2.08 | 1.06% |
| *K. pneumoniae* | steel | 254 | 0.92 | 0.167 | 0.182 | 2.08 | 1.98% |

Breakpoint doses read from their Fig. 4, in mJ/cm² (MRSA / *P. aeruginosa* / *K. pneumoniae*):

- 222 nm plastic: 4.79 / 3.68 / 5.19
- 222 nm steel: 4.71 / 4.69 / 4.62
- 254 nm plastic: 3.1 / 3.25 / 3.32
- 254 nm steel: 3.97 / 3.64 / 5.22

## Other quantitative sources

- **Petersen et al. 2025**, *Microbiol Spectr* (doi 10.1128/spectrum.02276-25, PMC12671110). 222 nm on surfaces.
  - *B. pumilus* spores: f 1e-4 to 5.7e-3.
  - *B. subtilis*: f 0.04 to 0.34.
  - *D. radiodurans*: f 0.03 to 0.36.
  - Many k2 fits came out at 0, and the standard errors are often larger than the estimates. Use these with caution.
- **Welch et al. 2026**, OC43 at 233 nm, dried:
  - plastic: k1 6.7, k2 0.97, f 0.07
  - glass: k1 7.2, k2 0.27, f 0.02
- **Martin**, *A. niger* in water at 254 nm: k1 0.197, k2 0.043, f 0.25. The curve also has a multihit shoulder.
- **Sharma et al. 2025**, 279 nm LED on surfaces: k2/k1 from 0.02 to 0.14, about 0.08 typical. No f is reported.
- **Gibson et al. 2021**, dried saliva droplets: k2/k1 0.12. The resistant fraction β was 13% for 2 µL droplets and 2% for 10 µL droplets.

## Mechanism (why f depends on preparation)

- **Kowalski 2020 cluster model.** Tailing comes from clustering or aggregation, so f depends on how the sample was prepared. It is not a fixed property of the species.
- **Mattle & Kohn 2012.** In MS2, tailing is attributed to genome recombination or repair.
- **Oppezzo 2024.** The tail is physiological and reversible.
- Hijnen 2006 and Coohill 2008 give no two-stage parameters. Tsantari 2025 was unusable.

Shielding by the medium (saliva, droplet size, surface roughness) raises f. Gibson's droplet-size result and Su's plastic-vs-steel differences both show this.

## Summary for choosing defaults

- **k2/k1.** Aerosol and surface far-UVC data cluster at about 0.04–0.15; the dataset mean is 0.13 and Su's median is about 0.07. Kowalski's 254 nm water data runs higher (median 0.24). k2 ≈ 0.1·k1 is a reasonable imputation.
- **f by medium:**
  - aerosol viruses (dataset): 0.3% for coronavirus; 6–8.5% for influenza and norovirus (Buonanno)
  - dried bacteria on surfaces (Su): 0.1–5%, typically about 1–3%
  - water (Kowalski): 3e-5 to 0.26, median about 0.3%
  - spores: about 1e-4 to 1e-3
- **Default aerosol f (undecided).** Headline effect versus v0.11.0 for 222 nm aerosol species that report no tail, with k2 = 0.1·k1:

  | f | t99 | t99.9 |
  |---|---|---|
  | 0.3% | ×1.04 | ×1.6 |
  | 1% | ×1.19 | ×3.3 |
  | 2.5% | up to ×2 | up to ×4.7 |

  eACH, CADR and t90 change by 2–8% at most. The default Human coronavirus card is essentially unchanged because that species has a measured tail.
