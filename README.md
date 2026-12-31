# SUGN: Scale-Token Unrolled Graph Network for Heterogeneous Viscoelastic Identification

Official code, pre-registered protocols, SHA-256 verification manifests, synchronized RTX 5090 latency benchmarks, and sealed evaluation ledgers for:

> **Recovering heterogeneous Kelvin–Voigt maps from sparse surface creep with a scale-token unrolled graph network**  
> Ranyang Li, Xiaoju Zhang, Nan Wei, Wufeng Liu, Xiaodong Guo, Chao Fan  
> *Submitted to Computer Methods in Applied Mechanics and Engineering (CMAME)*

![SUGN Framework](figures/fig1_framework.png)

## Highlights

- **Physics-guided scale-token graph refinement**: Grounded in two structural properties of the linearized Kelvin–Voigt stereo–inertial inverse operator—near-Kronecker separability of the prior-whitened Hessian (**1.35%** median relative Frobenius residual across all 960 sealed Round-3 operators) and exact inverse-linear ($F(cE,\tau)=c^{-1}F(E,\tau)$) modulus homogeneity—SUGN refines a Tikhonov anchor through 8 unrolled residual stages coupling self, 1-hop, 2-hop, and broadcast global scale-token streams.
- **Sealed three-round blind benchmark (avoiding the inverse crime)**: Evaluated across three chronologically SHA-256-sealed blind cohorts (**40 distinct curved surfaces, 960 conditions per round**) with mirrored vs. standard P1 tetrahedral meshes and elementwise vs. patchwise ground truth. Frozen three-seed SUGN attains **5.99%** modulus MAPE and **11.26%** viscosity MAPE on Round 3, beating all **17 primary comparators** (including a 1.92M-parameter wide patch graph and re-tuned width-192 official FNO/TFNO operators) under the pre-registered paired two-metric whole-surface bootstrap rule.
- **9.9× faster direction-free deployment (`SUGN-lite`)**: Controlled validation ablations show that the global scale token (`+0.0172` penalty if removed) and domain-randomized coverage (`+0.0240`) drive accuracy, whereas removing the three per-stage damped Gauss–Newton solves preserves blind accuracy (**6.00% / 11.24%**, Edge F1 **50.41%**) while cutting batch-64 GPU latency by **9.9×** (**1.179 → 0.119 ms/case**) on an RTX 5090.
- **Response-space decoupling**: High-order P2 withheld-load testing confirms that all 11 primary learned models collapse into a narrow **17.17%–17.41%** response-error band despite substantial map-space accuracy gaps.

## Sealed Round-3 Summary (40 Surfaces, 960 Conditions)

| Method | Params | $A_E$ (%) | $A_\eta$ (%) | Seen $A_E$ | Held $A_E$ | Edge F1 (%) | Edge FP (%) | P2 $D$ (%) | RTX 5090 ms (bs=1 / bs=64) | Verdict vs. SUGN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **SUGN (ours, 3-seed)** | 1.88M | **5.99** | **11.26** | **4.20** | 9.56 | **50.36** | **7.40** | 17.24 | 19.22 / 1.179 | Ref. |
| Wide patch graph | 1.92M | 6.33 | 11.76 | 4.63 | 9.73 | 48.86 | 7.62 | 17.41 | 2.43 / 0.038 | beats |
| Official FNO (192) | 3.12M | 6.30 | 11.65 | 4.73 | 9.44 | 50.16 | 8.68 | 17.40 | 4.43 / 0.064 | beats |
| Official TFNO (192) | 1.65M | 6.31 | 11.64 | 4.69 | 9.55 | 49.78 | 8.68 | **17.23** | 4.89 / 0.096 | beats |
| Original patch graph | 39.9k | 6.44 | 11.85 | 4.95 | 9.42 | 49.24 | 8.90 | 17.30 | 0.98 / 0.013 | beats |
| Total variation (TV) | — | 12.52 | 22.39 | 12.28 | 13.01 | 30.38 | 8.37 | 19.03 | — | beats |
| *SUGN-lite (secondary)* | 1.88M | *6.00* | *11.24* | *4.26* | *9.48* | *50.41* | *7.22* | *17.20* | **6.95 / 0.119** | tie |
| *SUGN (R3 aug., secondary)* | 1.88M | *5.51* | *10.39* | *4.19* | *8.14* | *52.14* | *8.26* | *17.12* | — | secondary |

*(Shared CPU Schur-complement feature derivation: 42.39 ms/case median across all feature-based learned models.)*

## Repository Structure

```text
SUGN-Viscoelastic-Inversion/
├── src/                  # SUGN (kugn.py), wide graph, FNO/TFNO baselines, training, prediction & analysis scripts
├── protocol/             # Pre-registered PROTOCOL.md, SHA-256 hash, frozen checkpoint manifests (R2 & R3)
├── results/              # Sealed Round 1–3 analysis JSONs, comparison_T3.csv, ablations_val.json, RTX 5090 timings
├── figures/              # Publication figure & table generation scripts and rendered 300 DPI PNGs
├── requirements.txt      # Tested Python 3.12 / PyTorch 2.8.0 dependencies
└── LICENSE               # MIT License
```

> **Note on naming**: In legacy training and prediction artifacts, SUGN is referenced under its internal development key `kugn` (Kronecker/Gauss–Newton-preconditioned unrolled graph network). All sealed manifests and CSV ledgers preserve this exact key for cryptographic traceability.

## Environment & Reproduction

Tested on Windows 11 with an NVIDIA GeForce RTX 5090 Laptop GPU (24 GB VRAM), Python 3.12, PyTorch 2.8.0 (`cu128`), and `neuraloperator==2.0.0`.

```bash
pip install -r requirements.txt

# Inspect the sealed Round-3 comparison ledger
python -c "import pandas as pd; print(pd.read_csv('results/comparison_T3.csv').to_string())"

# Inspect the synchronized RTX 5090 GPU latency & VRAM benchmark
python -c "import json; print(json.dumps(json.load(open('results/round3/inference_benchmark.json')), indent=2))"
```

The stereo–inertial palpation front-end simulator follows the physical USB gyroscope noise/timing profile implemented in our open-source [`EGO_Mo`](https://github.com/liranyang123456-commits/EGO_Mo) package (v1.1.0).

## License

Released under the MIT License. See [`LICENSE`](LICENSE) for details.
