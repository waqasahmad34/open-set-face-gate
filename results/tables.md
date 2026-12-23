## E1: clean baseline (test identities)

| Backbone | Rank-1 | AUROC | DIR@FPIR=1% | DIR@FPIR=0.1% |
|---|---|---|---|---|
| ArcFace ResNet-50 | 100.0% | 1.0000 | 99.8% | 21.1% |
| ArcFace MobileFaceNet | 100.0% | 0.9993 | 99.5% | 23.9% |

## E4: gated vs ungated, mixed-quality test probes (val reject rate 20%)

| Backbone | Gate | Coverage | FPIR | FNIR | False alert rate | Misid. rate |
|---|---|---|---|---|---|---|
| ArcFace ResNet-50 | No gate | 100.0% | 0.73% | 7.0% | 6.9% | 0.06% |
| ArcFace ResNet-50 | Random (control) | 80.1% | 0.80% | 7.6% | 7.6% | 0.05% |
| ArcFace ResNet-50 | Feature norm | 80.1% | 0.57% | 4.1% | 4.1% | 0.03% |
| ArcFace ResNet-50 | Heuristic cues | 79.7% | 0.91% | 3.7% | 3.7% | 0.00% |
| ArcFace ResNet-50 | Learned (ours) | 78.4% | 0.63% | 2.4% | 2.4% | 0.00% |
| ArcFace MobileFaceNet | No gate | 100.0% | 0.48% | 15.5% | 15.5% | 0.06% |
| ArcFace MobileFaceNet | Random (control) | 80.1% | 0.46% | 16.4% | 16.3% | 0.05% |
| ArcFace MobileFaceNet | Feature norm | 79.3% | 0.34% | 6.7% | 6.6% | 0.08% |
| ArcFace MobileFaceNet | Heuristic cues | 79.7% | 0.52% | 10.5% | 10.5% | 0.03% |
| ArcFace MobileFaceNet | Learned (ours) | 79.2% | 0.37% | 5.9% | 5.9% | 0.03% |

## E6: simulated camera passes (30 frames each)

| Backbone | Policy | False alerts / 1000 known passes | Strangers alerted | Median frames to alert |
|---|---|---|---|---|
| ArcFace ResNet-50 | no_gate_N1 | 363.9 | 100.0% | 0 |
| ArcFace ResNet-50 | no_gate_N3 | 235.4 | 99.9% | 2 |
| ArcFace ResNet-50 | no_gate_N5 | 144.3 | 99.8% | 4 |
| ArcFace ResNet-50 | gate_N1 | 110.8 | 98.9% | 0 |
| ArcFace ResNet-50 | gate_N3 | 61.6 | 98.0% | 2 |
| ArcFace ResNet-50 | gate_N5 | 38.0 | 96.9% | 4 |
| ArcFace MobileFaceNet | no_gate_N1 | 639.3 | 100.0% | 0 |
| ArcFace MobileFaceNet | no_gate_N3 | 459.0 | 100.0% | 2 |
| ArcFace MobileFaceNet | no_gate_N5 | 301.0 | 99.9% | 4 |
| ArcFace MobileFaceNet | gate_N1 | 264.3 | 99.5% | 0 |
| ArcFace MobileFaceNet | gate_N3 | 158.7 | 98.6% | 2 |
| ArcFace MobileFaceNet | gate_N5 | 88.5 | 97.5% | 4 |
