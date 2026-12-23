## E1: clean baseline (test identities)

| Backbone | Rank-1 | AUROC | DIR@FPIR=1% | DIR@FPIR=0.1% |
|---|---|---|---|---|
| ArcFace ResNet-50 | 80.3% | 0.9163 | 59.3% | 36.2% |
| ArcFace MobileFaceNet | 78.6% | 0.9031 | 51.3% | 39.6% |

## E4: gated vs ungated, mixed-quality test probes (val reject rate 20%)

| Backbone | Gate | Coverage | FPIR | FNIR | False alert rate | Misid. rate |
|---|---|---|---|---|---|---|
| ArcFace ResNet-50 | No gate | 100.0% | 0.12% | 40.7% | 40.5% | 0.12% |
| ArcFace ResNet-50 | Random (control) | 81.5% | 0.15% | 40.7% | 40.6% | 0.14% |
| ArcFace ResNet-50 | Feature norm | 75.5% | 0.16% | 32.7% | 32.6% | 0.16% |
| ArcFace ResNet-50 | Heuristic cues | 82.1% | 0.14% | 38.3% | 38.1% | 0.15% |
| ArcFace ResNet-50 | Learned (ours) | 82.3% | 0.14% | 33.6% | 33.5% | 0.14% |
| ArcFace MobileFaceNet | No gate | 100.0% | 0.97% | 48.7% | 48.0% | 0.70% |
| ArcFace MobileFaceNet | Random (control) | 81.5% | 0.61% | 48.9% | 48.1% | 0.85% |
| ArcFace MobileFaceNet | Feature norm | 77.0% | 0.16% | 32.8% | 32.6% | 0.15% |
| ArcFace MobileFaceNet | Heuristic cues | 82.1% | 1.14% | 43.4% | 42.9% | 0.59% |
| ArcFace MobileFaceNet | Learned (ours) | 82.3% | 0.29% | 35.9% | 35.5% | 0.44% |

## E6: simulated camera passes (30 frames each)

| Backbone | Policy | False alerts / 1000 known passes | Strangers alerted | Median frames to alert |
|---|---|---|---|---|
| ArcFace ResNet-50 | no_gate_N1 | 421.6 | 99.8% | 0 |
| ArcFace ResNet-50 | no_gate_N3 | 415.4 | 99.8% | 2 |
| ArcFace ResNet-50 | no_gate_N5 | 409.2 | 99.8% | 4 |
| ArcFace ResNet-50 | gate_N1 | 296.9 | 88.9% | 0 |
| ArcFace ResNet-50 | gate_N3 | 291.3 | 88.7% | 2 |
| ArcFace ResNet-50 | gate_N5 | 287.1 | 88.6% | 4 |
| ArcFace MobileFaceNet | no_gate_N1 | 514.9 | 99.8% | 0 |
| ArcFace MobileFaceNet | no_gate_N3 | 508.3 | 99.8% | 2 |
| ArcFace MobileFaceNet | no_gate_N5 | 501.5 | 99.7% | 4 |
| ArcFace MobileFaceNet | gate_N1 | 330.6 | 89.9% | 0 |
| ArcFace MobileFaceNet | gate_N3 | 324.4 | 89.8% | 2 |
| ArcFace MobileFaceNet | gate_N5 | 318.8 | 89.6% | 4 |
