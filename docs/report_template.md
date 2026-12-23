---
title: "Quality-Gated Open-Set Face Recognition with Real-Time Unknown-Person Alerting"
subtitle: "Project report, Advanced Artificial Intelligence course"
author: "Waqas Ahmad"
date: "December 2026"
---

# Summary

This project builds a camera system that recognises enrolled people and raises
an alert for anyone who is not enrolled. Before any face is judged, a
**quality gate** checks whether the face is reliable enough. Unreliable faces
are skipped, so the system answers *known*, *unknown* or *low quality, wait for
a better frame*. Alerts fire only when one tracked person stays unknown over
several good-quality frames.

All thresholds were chosen on validation identities and measured on separate
test identities. Under these conditions:

- **LFW with synthetic camera degradations:** the learned gate lowered the
  rate at which known people were wrongly reported as unknown from
  **{{NGfa}}% to {{LGfa}}%** (ArcFace ResNet-50; {{LGred}}% fewer). The
  false-accept rate did not rise, and {{LGcov}}% of faces were still judged. A
  random gate of the same size gave no benefit.
- **TinyFace (real low-resolution faces):** the effect was smaller,
  **{{TFNGfa}}% to {{TFLGfa}}%**.
- **Simulated camera passes:** the gate plus a five-frame rule reduced false
  alerts from **{{TrkNGone}} to {{TrkGfive}} per 1000 passes** of known people,
  while still alerting on {{TrkGfiveStr}}% of strangers.

Every number in this report is generated from the result files by
`uv run facegate paper-assets`.

# 1. Research question

> Does rejecting low-quality faces before open-set matching reduce false
> "unknown" alerts and false accepts, compared with the same system without the
> gate, at the same false-accept rate?

Sub-questions:

1. How much do realistic image problems (blur, low resolution, compression, low
   light, occlusion) hurt a modern open-set face recognition system? (E2)
2. Which quality score best predicts recognition errors? (E3, E8)
3. Does a quality gate reduce false alerts, and is the gain more than what
   skipping the same number of random faces would give? (E4, E5, E9)
4. Does combining the gate with a multi-frame alert rule reduce false alerts
   further, and at what cost in missed strangers? (E6)
5. Can the system run on an ordinary CPU? (E7)

# 2. Motivation

A watch-list camera must solve **open-set** identification. Unlike a phone
unlock, it has to answer "none of the enrolled people" for most passers-by.
The standard rule compares a face embedding with every enrolled template and
calls the person *unknown* if the best similarity is below a threshold τ.

In real cameras many frames are poor: people move (motion blur), stand far away
(low resolution), walk through shadow (low light), or are partly hidden
(occlusion). Poor faces produce embeddings that drift away from the person's
enrolment, which causes two errors:

- **False alert:** a known person scores below τ and is reported as unknown.
  Operators quickly learn to ignore a system that does this often.
- **False accept:** a degraded stranger happens to score above τ and is let
  through. This is the more dangerous error.

Moving τ only trades one error for the other. A video stream, however, offers
many frames of the same person, so the system can afford to *wait* for a good
frame. This project measures how much that helps.

# 3. Background and related work

- **Face recognition.** ArcFace [3] trains embeddings with an additive angular
  margin, so the cosine similarity between two embeddings reflects identity.
  We use the public InsightFace [24] ArcFace models trained on WebFace600K [6], a
  ResNet-50 [7] and a MobileFaceNet [8], and the SCRFD detector [4].
- **Face image quality assessment (FIQA).** FIQA estimates how useful a face
  image is for recognition [12]. Examples are SER-FIQ [11] (embedding
  stability), MagFace [9] (feature norm as quality) and CR-FIQA [10] (relative
  classifiability). AdaFace [5] builds quality into training. Quality measures
  are normally evaluated with error-versus-discard curves [13].
- **Open-set recognition.** Open-set recognition [14, 15] requires rejecting
  inputs from unseen classes. We report the ISO/IEC 19795-1 [16] and NIST FRVT
  [17] identification metrics.
- **Tracking.** The tracker follows the two-stage association idea of
  ByteTrack [18]: confident detections are matched first, weak ones second.

What is new here is not any single component. It is the combination of a
quality gate, a jointly calibrated open-set threshold and a tracked alert rule,
evaluated at the level an operator experiences (false alerts per pass) and
compared against a random-discard control.

# 4. Data

## 4.1 LFW (main benchmark)

Labeled Faces in the Wild [1] has {{LFWimgs}} images of {{LFWids}} people. We
use the deep-funneled release [2]. It contains no unknown-person protocol, so
we built one (`src/facegate/data/protocol.py`):

- **Known people:** the {{GalIds}} people with at least 4 images. Two images
  each are enrolled ({{GalImgs}} gallery images). Up to 4 more images per
  person are *mated* probes.
- **Unknown people:** 2,000 other people, one image each, used as *non-mated*
  probes. They are never enrolled.
- **Validation / test split by person:** no person appears on both sides.
  Thresholds and the quality model are fitted on validation people only.
- **Degradations:** each probe appears clean and with 4 random degradations.
  The degradations are applied to the full image before detection, as a camera
  would produce them.

{{TABLE:data}}

| Degradation | Severity 1 | Severity 2 | Severity 3 |
|---|---|---|---|
| Gaussian blur (σ, px) | 1.5 | 3.0 | 5.0 |
| Motion blur (length, px, random angle) | 7 | 13 | 21 |
| Low resolution (down-sampling factor) | 3 | 5 | 8 |
| JPEG quality | 20 | 10 | 5 |
| Low light (gain; noise σ) | 0.45; 4 | 0.25; 7 | 0.12; 10 |
| Occlusion (bar height, % of image) | 15 | 25 | 35 |

## 4.2 TinyFace (real low resolution)

TinyFace [19] contains face crops of about 20×16 pixels collected in
uncontrolled conditions. We used its test set: 2,569 people with
`Gallery_Match` and `Probe` images. Half of the people were enrolled, and all
probes were split by person into validation and test sets
(`src/facegate/data/tinyface.py`). The crops are tiny, so they are upscaled 4×
before detection. The 153k distractor images were not used.

## 4.3 Cleaning and data quality

- Images without a detected face count as *failures to acquire*. They are
  excluded for every method alike, and the detection rate is reported.
- For LFW, the face closest to the image centre is used, because LFW images are
  centred on the labelled person.
- **LFW label noise.** The two highest-scoring "strangers" in validation appear
  to be enrolled people filed under another name (`Wang_Nan` vs `Nan_Wang`, and
  one `Carlos_Ruckauf` image that matches `Eduardo_Duhalde`). With only 1,000
  non-mated probes, operating points below FPIR = 1% depend on such single
  images, so 1% is the main operating point.

# 5. Method

## 5.1 Pipeline

```
frame → detect + align → quality cues → embed → quality score → gate
      → gallery match → KNOWN / UNKNOWN / LOW_QUALITY → tracker → alert
```

| Stage | Implementation | File |
|---|---|---|
| Detection | SCRFD-10G (ONNX), own anchor decoding and NMS | `detect.py` |
| Alignment | 5-landmark similarity transform (Umeyama [20]) to the 112×112 ArcFace template | `align.py` |
| Embedding | ArcFace ResNet-50 or MobileFaceNet; L2-normalised 512-d vector plus raw norm | `embed.py` |
| Gallery | one template per person: normalised mean of enrolment embeddings | `gallery.py` |
| Decision | three-way rule below | `decision.py` |
| Tracking | IoU tracker with ByteTrack-style two-stage association | `track.py` |
| Alerts | JSON-lines log, snapshot, optional Telegram message | `alert.py` |

## 5.2 Features

| Group | Features | Used for |
|---|---|---|
| Detection | box, confidence, 5 landmarks | alignment, hard checks |
| Quality | sharpness (variance of the Laplacian [21]), inter-eye distance, brightness, contrast, yaw and pitch proxies from landmarks, detector score, ArcFace feature norm | quality score |
| Identity | 512-d ArcFace embedding, cosine similarity to each template | known or unknown |
| Temporal | track ID, consecutive unknown frames, best quality on the track | alert decision |

The **yaw proxy** is the horizontal offset of the nose from the midpoint of the
eyes, divided by the eye distance (0 = frontal). The **pitch proxy** is the
nose's position between the eye line and the mouth line, relative to the
typical frontal value.

## 5.3 Quality scores compared

| Score | Description |
|---|---|
| Random | random numbers: the control |
| Feature norm | length of the raw ArcFace vector (no extra cost) |
| Heuristic | mean of standardised sharpness, size, contrast and detector score, minus yaw (no learning) |
| **Learned (ours)** | gradient-boosted regressor [22, 23] on all cues, trained to predict the face's *genuine score*: its similarity to its own enrolment. Fitted on validation people only. |

## 5.4 Decision rule and calibration

For a face with best score *s* and quality *q*:

- **LOW_QUALITY** if *q* < *q*~min~;
- otherwise **KNOWN** if *s* ≥ τ, else **UNKNOWN**.

Calibration on validation people only:

1. *q*~min~ is the quality value that rejects a chosen share of validation
   faces (main setting 20%; 10% and 30% also reported).
2. τ is set on the validation non-mated probes that *pass* the gate, for
   FPIR = 1%.
3. Both values are frozen and applied unchanged to the test people.

Each gated system therefore runs at the same nominal false-accept rate as the
ungated one, which makes the comparison fair.

The live system can also apply optional hard checks (minimum inter-eye
distance, maximum head turn, minimum detector score; `gate.*` in the config).
They are switched off in every experiment and in the generated
`configs/calibrated.yaml`, so the demo runs at exactly the evaluated operating
point.

## 5.5 Alert policy

An alert fires when a track has *N* consecutive UNKNOWN verdicts.
LOW_QUALITY frames neither count nor reset the streak (there is no new
evidence), and a KNOWN verdict resets it. After an alert, a cooldown prevents
repeated alerts for the same person.

# 6. Experimental setup

| ID | Experiment | Question |
|---|---|---|
| E1 | Clean baseline | How good is the system without degradations? |
| E2 | Degradation sweep (6 types × 3 severities, 400 test probes) | How much does each problem hurt? |
| E3 | Error-versus-discard curves, rank correlation with the genuine score | Does each quality score predict errors? |
| E4 | Gated vs ungated on mixed-quality test probes | Does the gate reduce errors at the same FPIR? |
| E5 | E1–E4 for ResNet-50 and MobileFaceNet | Does the result hold for a different backbone? |
| E6 | Simulated camera passes, *N* = 1, 3, 5, with and without the gate | What does the operator see? |
| E7 | Per-stage timing | Does it run on CPU? |
| E8 | Permutation importance of cues | What does the learned quality model rely on? |
| E9 | E1, E3, E4 and E6 on TinyFace | Does it hold for real low-resolution faces? |

**Metrics.**

- **FPIR:** share of non-mated (stranger) probes accepted as someone.
- **FNIR:** share of mated probes not correctly identified. It is the sum of
  the **false-alert rate** (best score below τ) and the **misidentification
  rate** (accepted as the wrong person).
- **DIR = 1 − FNIR.**
- **Coverage:** share of test faces that pass the gate.
- **AUROC:** how well the best score separates known from unknown probes.
- **Spearman ρ:** rank correlation between a quality score and the genuine
  score.
- **Alert-level measures:** false alerts per 1000 passes of known people, and
  the share of strangers alerted.

**Simulated passes (E6).** Labelled surveillance video of consenting people
was not available. A pass is therefore {{TrkFrames}} frames drawn from one test
person's processed images. With probability {{TrkPersist}}, a frame repeats the
previous one, which imitates the correlation between neighbouring video frames.
Five passes are simulated per person.

**Environment.** Python 3.11, ONNX Runtime on CPU, a 2-core 2.3 GHz Xeon, no
GPU. All random choices are seeded (`data.seed: 0`). Feature extraction took
about two hours, and every experiment afterwards runs in seconds from the
cache.

# 7. Results

In the tables, **R50** is ArcFace ResNet-50 and **MBF** is ArcFace
MobileFaceNet.

## 7.1 Clean baseline (E1)

{{TABLE:clean}}

On clean LFW the system is essentially perfect, so LFW alone cannot reveal a
quality problem. TinyFace is much harder even without synthetic damage.

## 7.2 Effect of degradations (E2)

Each cell shows FNIR at the clean-calibrated threshold, with the
face-detection rate in brackets.

{{TABLE:degradations}}

![FNIR by degradation type and severity](../results/figures/degradations.png)

Mild problems barely matter. Severe ones are serious: for ResNet-50, FNIR
reaches {{DegLowRes}}% for severe low resolution, {{DegMotion}}% for strong
motion blur and {{DegOcc}}% for heavy occlusion. Almost all of these errors are
false alerts, not misidentifications. MobileFaceNet degrades faster than
ResNet-50.

## 7.3 Does quality predict errors? (E3, E8)

The table shows the Spearman correlation between each quality score and the
genuine score, on test identities.

{{TABLE:spearman}}

![Error versus discard, LFW, ResNet-50](../results/figures/edc_r50.png)

![Error versus discard, TinyFace, ResNet-50](../results/tinyface/figures/edc_r50.png)

Discarding faces by any real quality score lowers the false-alert rate, while
random discarding does not. On LFW the learned score is clearly best. On
TinyFace the feature norm is as good as or better than the learned score.

Most important cues of the learned model (permutation importance):

{{TABLE:cues}}

## 7.4 Gated vs ungated recognition (E4, E5)

**LFW (mixed-quality test probes, validation reject rate 20%)**

{{TABLE:gated_lfw}}

**TinyFace (validation reject rate 20%)**

{{TABLE:gated_tinyface}}

**Effect of the reject rate (learned gate)**

{{TABLE:reject_sweep}}

## 7.5 Tracked alerts (E6)

![False alerts per 1000 known-person passes, LFW](../results/figures/tracking.png)

{{TABLE:tracking}}

"Median alert frame" is the frame of the pass on which a stranger was first
alerted (1 = the first frame).

## 7.6 Speed (E7)

{{TABLE:speed}}

## 7.7 Video demo (real footage)

The full live pipeline was run on an openly licensed corridor video (Intel
`sample-videos` [25], CC BY 4.0) in which seven people walk towards the camera.
Four of them were enrolled as `Staff_A` to `Staff_D` from a *different* clip of
the same people (`face-demographics-walking.mp4`). The test clip
(`face-demographics-walking-and-pause.mp4`) was processed at 6 frames per second
with the validation-calibrated thresholds. The same clip was then processed
with the gate switched off (τ calibrated for the ungated system).

{{TABLE:demo}}

Both settings identify all four enrolled people, raise no alert on any of
them, and alert on all three visitors. The difference is what the gate is
designed for. Without it, faces far down the corridor received
{{DemoOtherUnkNoGate}} UNKNOWN verdicts on short or split tracks, and one visitor
was alerted twice because the tracker split her track while she was far away.
With the gate, those distant faces are skipped, so no unknown label appears
until a face is close enough to judge, and each visitor is alerted once,
2–4 seconds later. This is a single clip: it illustrates the behaviour and is
not a statistical result.

![Same frame of the test clip with the gate on (left) and off (right)](../results/demo/demo_comparison.jpg)

Annotated videos (green box: known, red: unknown, grey: skipped as low quality,
mostly people still far down the corridor):

- gate on: `results/demo/demo_annotated.mp4`
- gate off: `results/demo/demo_annotated_no_gate.mp4`

# 8. Interpretation

1. **The gate works when errors come from bad frames.** On LFW, where errors
   are caused by damaged images of otherwise easy faces, the learned gate
   removed {{LGred}}% of false alerts for ResNet-50 ({{LGredMbf}}% for
   MobileFaceNet). FPIR did not rise.
2. **The gain is real, not an effect of judging fewer faces.** A random gate
   that skips the same share of faces gives no improvement (its false-alert
   rate is even slightly higher).
3. **Learning helps, but only where the cues carry information.** On LFW the
   learned score beats the feature norm and the heuristic. On tiny TinyFace
   crops, sharpness and pose estimates are unreliable, and the feature norm
   alone does as well.
4. **Gate and multi-frame rule complement each other.** On LFW the gate alone
   cut false alerts from {{TrkNGone}} to {{TrkGone}} per thousand known-person
   passes. The five-frame rule alone reached {{TrkNGfive}}, and both together
   {{TrkGfive}}, while {{TrkGfiveStr}}% of strangers were still alerted.
5. **Hard identities are a different problem.** On TinyFace the multi-frame rule
   barely helped ({{TFTrkNGone}} to {{TFTrkGfive}} per 1000 with the gate). When
   every image of a person is hard, more frames do not help; a stronger or
   quality-aware backbone (e.g. AdaFace) is needed.
6. **Trade-off.** Every skipped face is a frame without a verdict. In video this
   mostly delays a decision, but a stranger who only ever shows poor frames may
   pass without an alert (E6: strangers alerted fall from 100% to
   {{TrkGfiveStr}}%). A deployment could flag such long low-quality tracks for a
   human to review.

# 9. Changes from the progress presentation

| Progress presentation | Final project | Reason |
|---|---|---|
| ArcFace vs a Vision Transformer (ViT) backbone | ArcFace ResNet-50 vs ArcFace MobileFaceNet | Face-trained ViT weights were not reachable in the build environment. The comparison still tests whether the gate helps two different deep architectures, a heavy and a mobile one. |
| CR-FIQA as the quality score | Learned quality model on interpretable cues + ArcFace feature norm, compared with the feature norm, a heuristic and a random control | Transparent, needs no second network, and it can be checked against a random control. CR-FIQA is future work. |
| LFW + IJB-C | LFW + TinyFace | IJB-C is no longer distributed. TinyFace provides real low-resolution faces. |
| Own webcam recordings | Simulated camera passes + a public sample video | Recording consenting participants was not possible in time. The demo uses openly licensed footage. |
| False alerts per hour | False alerts per 1000 passes of known people | Passes are the natural unit of the simulation. Per-hour figures depend on how many people walk past a camera. |

# 10. Limitations

- LFW degradations are synthetic. TinyFace is the only real low-quality test.
- The tracking experiment uses simulated passes built from still images, not
  real video. A recorded test with consenting participants is future work.
- The gallery holds hundreds of people, not a large watch list.
- There is no anti-spoofing: a printed photo or a screen is not detected.
- All models are pretrained (InsightFace releases, non-commercial research use).
  No network was trained from scratch, and a face-trained Vision Transformer
  backbone was not available in this environment.
- LFW label noise limits how reliably very low FPIR values can be measured.
- The video demo (Section 7.7) uses one public sample clip with seven people. It
  shows the system working end to end but is not a statistical evaluation.

# 11. Reproducibility

```bash
uv sync
uv run facegate download-models
uv run facegate prepare && uv run facegate extract && uv run facegate evaluate
uv run facegate extract-tinyface && uv run facegate evaluate-tinyface
uv run facegate speed
uv run facegate demo --out results/demo     # video demo (downloads two CC BY sample clips)
uv run facegate paper-assets     # regenerates this report's numbers, tables and the paper
```

Live camera demo (settings in `.env`, template `.env.example`):

```bash
uv run facegate setup                 # .env and models
uv run facegate capture --name Waqas  # the camera takes the photos and enrols the person
uv run facegate live                  # recognition and unknown-person alerts
```

Code: `src/facegate/` (documented modules, unit tests in `tests/`). Results:
`results/metrics.json`, `results/tinyface/metrics.json`, `results/speed.json`.

# 12. Ethics

Face recognition affects privacy. The public datasets were used only for
research, under their terms, and are not redistributed. The live demo should
only be run on people who have agreed to it. Alerts store a cropped snapshot
locally, and Telegram credentials are read only from environment variables or the git-ignored `.env` file.

# 13. Use of AI tools

Claude Code (Anthropic) [26] was used for research and development: literature
search, writing and testing the code, running the experiments, and language
editing. All results come from the released code.

# References

[1] G. B. Huang, M. Ramesh, T. Berg, E. Learned-Miller. Labeled Faces in the Wild: A database for studying face recognition in unconstrained environments. UMass Amherst, Tech. Rep. 07-49, 2007. <https://people.cs.umass.edu/~elm/papers/lfw.pdf>

[2] G. B. Huang, M. Mattar, H. Lee, E. Learned-Miller. Learning to align from scratch. NeurIPS, 2012. <https://proceedings.neurips.cc/paper/2012/hash/d81f9c1be2e08964bf9f24b15f0e4900-Abstract.html>

[3] J. Deng, J. Guo, N. Xue, S. Zafeiriou. ArcFace: Additive angular margin loss for deep face recognition. CVPR, pp. 4690–4699, 2019. <https://openaccess.thecvf.com/content_CVPR_2019/html/Deng_ArcFace_Additive_Angular_Margin_Loss_for_Deep_Face_Recognition_CVPR_2019_paper.html>

[4] J. Guo, J. Deng, A. Lattas, S. Zafeiriou. Sample and computation redistribution for efficient face detection. ICLR, 2022. <https://arxiv.org/abs/2105.04714>

[5] M. Kim, A. K. Jain, X. Liu. AdaFace: Quality adaptive margin for face recognition. CVPR, 2022. <https://arxiv.org/abs/2204.00964>

[6] Z. Zhu et al. WebFace260M: A benchmark unveiling the power of million-scale deep face recognition. CVPR, pp. 10492–10502, 2021. <https://openaccess.thecvf.com/content/CVPR2021/html/Zhu_WebFace260M_A_Benchmark_Unveiling_the_Power_of_Million-Scale_Deep_Face_CVPR_2021_paper.html>

[7] K. He, X. Zhang, S. Ren, J. Sun. Deep residual learning for image recognition. CVPR, 2016. <https://arxiv.org/abs/1512.03385>

[8] S. Chen, Y. Liu, X. Gao, Z. Han. MobileFaceNets: Efficient CNNs for accurate real-time face verification on mobile devices. CCBR, 2018. <https://arxiv.org/abs/1804.07573>

[9] Q. Meng, S. Zhao, Z. Huang, F. Zhou. MagFace: A universal representation for face recognition and quality assessment. CVPR, pp. 14225–14234, 2021. <https://openaccess.thecvf.com/content/CVPR2021/html/Meng_MagFace_A_Universal_Representation_for_Face_Recognition_and_Quality_Assessment_CVPR_2021_paper.html>

[10] F. Boutros, M. Fang, M. Klemt, B. Fu, N. Damer. CR-FIQA: Face image quality assessment by learning sample relative classifiability. CVPR, 2023. <https://openaccess.thecvf.com/content/CVPR2023/papers/Boutros_CR-FIQA_Face_Image_Quality_Assessment_by_Learning_Sample_Relative_Classifiability_CVPR_2023_paper.pdf>

[11] P. Terhörst, J. N. Kolf, N. Damer, F. Kirchbuchner, A. Kuijper. SER-FIQ: Unsupervised estimation of face image quality based on stochastic embedding robustness. CVPR, pp. 5650–5659, 2020. <https://openaccess.thecvf.com/content_CVPR_2020/papers/Terhorst_SER-FIQ_Unsupervised_Estimation_of_Face_Image_Quality_Based_on_Stochastic_CVPR_2020_paper.pdf>

[12] T. Schlett, C. Rathgeb, O. Henniger, J. Galbally, J. Fierrez, C. Busch. Face image quality assessment: A literature survey. ACM Computing Surveys 54(10s), article 210, 2022. <https://doi.org/10.1145/3507901>

[13] P. Grother, E. Tabassi. Performance of biometric quality measures. IEEE TPAMI 29(4):531–543, 2007. <https://doi.org/10.1109/TPAMI.2007.1019>

[14] M. Günther, S. Cruz, E. M. Rudd, T. E. Boult. Toward open-set face recognition. CVPR Workshops, pp. 573–582, 2017. <https://doi.org/10.1109/CVPRW.2017.85>

[15] C. Geng, S.-J. Huang, S. Chen. Recent advances in open set recognition: A survey. IEEE TPAMI 43(10):3614–3631, 2021. <https://doi.org/10.1109/TPAMI.2020.2981604>

[16] ISO/IEC 19795-1:2021. Biometric performance testing and reporting, Part 1: Principles and framework. <https://www.iso.org/standard/73515.html>

[17] P. Grother, M. Ngan, K. Hanaoka. Face Recognition Vendor Test (FRVT) Part 2: Identification. NISTIR 8271, 2019. <https://doi.org/10.6028/NIST.IR.8271>

[18] Y. Zhang et al. ByteTrack: Multi-object tracking by associating every detection box. ECCV, LNCS 13682, pp. 1–21, 2022. <https://doi.org/10.1007/978-3-031-20047-2_1>

[19] Z. Cheng, X. Zhu, S. Gong. Low-resolution face recognition. ACCV, pp. 605–621, 2018. <https://doi.org/10.1007/978-3-030-20893-6_38>

[20] S. Umeyama. Least-squares estimation of transformation parameters between two point patterns. IEEE TPAMI 13(4):376–380, 1991. <https://doi.org/10.1109/34.88573>

[21] S. Pertuz, D. Puig, M. A. Garcia. Analysis of focus measure operators for shape-from-focus. Pattern Recognition 46(5):1415–1432, 2013. <https://doi.org/10.1016/j.patcog.2012.11.011>

[22] J. H. Friedman. Greedy function approximation: A gradient boosting machine. Annals of Statistics 29(5):1189–1232, 2001. <https://doi.org/10.1214/aos/1013203451>

[23] F. Pedregosa et al. Scikit-learn: Machine learning in Python. JMLR 12:2825–2830, 2011. <https://jmlr.org/papers/v12/pedregosa11a.html>

[24] InsightFace contributors. InsightFace: 2D and 3D face analysis project (model packs buffalo_l and buffalo_s). <https://github.com/deepinsight/insightface>

[25] Intel Corporation. Sample videos for computer-vision demos, CC BY 4.0. <https://github.com/intel-iot-devkit/sample-videos>

[26] Anthropic. Claude Code, an agentic coding tool. <https://code.claude.com/docs/en/overview>
