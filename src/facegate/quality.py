"""Face quality measures and the quality gate.

The gate decides whether a face is reliable enough to be judged at all. It
looks at three kinds of evidence:

1. **Interpretable cues** measured on the image and the landmarks: sharpness
   (variance of the Laplacian), face size, brightness, contrast, head pose and
   the detector's own confidence.
2. **Model-internal quality**: the length of the raw ArcFace embedding
   ("feature norm"), which tends to be larger for clear, frontal faces.
3. **A learned combination** of 1 and 2 (:class:`LearnedQuality`), fitted on the
   *validation* identities to predict how well a face will match its own
   enrolment (its genuine similarity). This follows the idea behind
   utility-based quality estimators such as CR-FIQA, but uses a small,
   transparent regressor instead of a second deep network.

The gate itself (:class:`QualityGate`) combines hard sanity checks (minimum
size, maximum head turn) with a threshold on the chosen quality score.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

# Order of the cue vector used by the learned model; keep in sync with `as_vector`.
FEATURE_NAMES = [
    "feature_norm",
    "log_sharpness",
    "log_eye_distance",
    "brightness",
    "contrast",
    "abs_yaw",
    "abs_pitch",
    "det_score",
]


@dataclass
class QualityCues:
    """Interpretable quality measurements for one face."""

    sharpness: float  # variance of the Laplacian of the aligned grey crop
    eye_distance: float  # inter-ocular distance in original image pixels
    brightness: float  # mean grey level of the crop, 0..255
    contrast: float  # standard deviation of the grey crop
    yaw: float  # head-turn proxy, about -1..1 (0 = frontal)
    pitch: float  # head-tilt proxy (0 = typical frontal geometry)
    det_score: float  # detector confidence
    feature_norm: float = 0.0  # length of the raw embedding (filled after embedding)

    def as_vector(self) -> np.ndarray:
        """Feature vector in the order of FEATURE_NAMES."""
        return np.array(
            [
                self.feature_norm,
                np.log1p(self.sharpness),
                np.log1p(self.eye_distance),
                self.brightness,
                self.contrast,
                abs(self.yaw),
                abs(self.pitch),
                self.det_score,
            ],
            dtype=np.float32,
        )

    def to_dict(self) -> dict:
        return asdict(self)


def pose_proxies(kps: np.ndarray) -> tuple[float, float]:
    """Rough yaw and pitch from 5 landmarks (no 3D model needed).

    * Yaw: horizontal offset of the nose from the eye midpoint, divided by the
      eye distance. A frontal face gives about 0; a strong turn approaches +-1.
    * Pitch: where the nose sits between the eye line and the mouth line. For a
      typical frontal face this ratio is about 0.45; we report the deviation.
    """
    left_eye, right_eye, nose, left_mouth, right_mouth = kps
    eye_mid = (left_eye + right_eye) / 2
    mouth_mid = (left_mouth + right_mouth) / 2
    eye_dist = max(float(np.linalg.norm(right_eye - left_eye)), 1e-6)
    yaw = float((nose[0] - eye_mid[0]) / eye_dist)
    span = max(float(mouth_mid[1] - eye_mid[1]), 1e-6)
    pitch = float((nose[1] - eye_mid[1]) / span - 0.45)
    return yaw, pitch


def measure_cues(aligned_bgr: np.ndarray, kps: np.ndarray, det_score: float) -> QualityCues:
    """Compute the interpretable cues for an aligned crop and its landmarks."""
    grey = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
    # Use the central region only, so the black warp border does not count as an edge.
    centre = grey[16:96, 16:96]
    sharpness = float(cv2.Laplacian(centre, cv2.CV_64F).var())
    yaw, pitch = pose_proxies(kps)
    return QualityCues(
        sharpness=sharpness,
        eye_distance=float(np.linalg.norm(kps[1] - kps[0])),
        brightness=float(centre.mean()),
        contrast=float(centre.std()),
        yaw=yaw,
        pitch=pitch,
        det_score=float(det_score),
    )


class LearnedQuality:
    """Small regressor that predicts a face's utility from its cues.

    Training target: the cosine similarity between a probe and its own
    identity's gallery template (the *genuine score*). A face that would match
    its own enrolment well is, by definition, useful for recognition.

    Only validation identities are used for fitting, so test results are not
    optimistic.
    """

    def __init__(self, random_state: int = 0) -> None:
        self.model = HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            random_state=random_state,
        )
        self.fitted = False

    def fit(self, cues: np.ndarray, genuine_scores: np.ndarray) -> LearnedQuality:
        self.model.fit(cues, genuine_scores)
        self.fitted = True
        return self

    def predict(self, cues: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("LearnedQuality.fit must be called first")
        return self.model.predict(cues).astype(np.float32)


@dataclass
class QualityGate:
    """Pass/skip decision for one face.

    A face passes only if it clears every hard check **and** its quality score
    reaches ``min_quality``. Hard checks catch faces that are clearly unusable
    regardless of the learned score (tiny, strongly turned, doubtful detection).

    ``min_quality`` is not hand-set: :func:`facegate.eval.experiments` chooses it
    on validation data for a target rejection rate and stores it in the config.
    """

    min_quality: float = -np.inf
    min_eye_distance: float = 0.0
    max_abs_yaw: float = np.inf
    min_det_score: float = 0.0

    def hard_checks(self, cues: QualityCues) -> bool:
        return (
            cues.eye_distance >= self.min_eye_distance
            and abs(cues.yaw) <= self.max_abs_yaw
            and cues.det_score >= self.min_det_score
        )

    def passes(self, cues: QualityCues, quality_score: float) -> bool:
        return self.hard_checks(cues) and quality_score >= self.min_quality
