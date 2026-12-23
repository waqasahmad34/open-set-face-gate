"""Unit tests for the parts that do not need model weights."""

import numpy as np
import pytest

from facegate.align import ARCFACE_TEMPLATE, align_face, crop_with_margin, similarity_transform
from facegate.data.degrade import TYPES, Degradation, apply, random_variants
from facegate.data.protocol import build_protocol, summarize
from facegate.decision import Outcome, decide, decide_batch
from facegate.eval import metrics as M
from facegate.gallery import Gallery
from facegate.quality import QualityCues, QualityGate, pose_proxies
from facegate.track import AlertPolicy, IoUTracker, Track, iou_matrix


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# ------------------------------------------------------------------ alignment
def test_similarity_transform_recovers_known_transform():
    angle, scale, shift = np.deg2rad(12), 1.7, np.array([5.0, -3.0])
    R = scale * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    src = ARCFACE_TEMPLATE
    dst = src @ R.T + shift
    M_ = similarity_transform(src, dst)
    np.testing.assert_allclose(M_[:, :2], R, atol=1e-4)
    np.testing.assert_allclose(M_[:, 2], shift, atol=1e-3)


def test_align_face_output_shape():
    img = np.random.default_rng(0).integers(0, 255, (200, 200, 3), dtype=np.uint8)
    crop = align_face(img, ARCFACE_TEMPLATE * 1.5 + 20)
    assert crop.shape == (112, 112, 3)


# ------------------------------------------------------------------ quality
def test_crop_with_margin_pads_and_stays_inside_image():
    img = np.zeros((100, 200, 3), np.uint8)
    assert crop_with_margin(img, np.array([50, 40, 70, 60]), 0.5).shape == (40, 40, 3)
    assert crop_with_margin(img, np.array([-5, -5, 20, 20]), 0.2).shape == (25, 25, 3)


def test_pose_proxies_frontal_template_is_near_zero():
    yaw, pitch = pose_proxies(ARCFACE_TEMPLATE)
    assert abs(yaw) < 0.05
    assert abs(pitch) < 0.1


def test_pose_proxy_detects_turn():
    turned = ARCFACE_TEMPLATE.copy()
    turned[2, 0] += 20  # nose moved sideways
    yaw, _ = pose_proxies(turned)
    assert yaw > 0.5


def test_quality_gate_hard_checks_and_threshold():
    cues = QualityCues(
        sharpness=100,
        eye_distance=30,
        brightness=120,
        contrast=40,
        yaw=0.1,
        pitch=0.0,
        det_score=0.9,
    )
    gate = QualityGate(min_quality=0.5, min_eye_distance=10, max_abs_yaw=0.6, min_det_score=0.5)
    assert gate.passes(cues, 0.6)
    assert not gate.passes(cues, 0.4)  # quality too low
    cues.yaw = 0.9
    assert not gate.passes(cues, 0.9)  # head turned too far


# ------------------------------------------------------------------ decision
def test_three_way_decision():
    assert decide(0.5, 0.3) == Outcome.KNOWN
    assert decide(0.1, 0.3) == Outcome.UNKNOWN
    assert decide(0.9, 0.3, passed_gate=False) == Outcome.LOW_QUALITY
    out = decide_batch(np.array([0.5, 0.1, 0.9]), 0.3, np.array([True, True, False]))
    assert list(out) == ["known", "unknown", "low_quality"]


# ------------------------------------------------------------------ gallery
def test_gallery_matches_nearest_template():
    rng = np.random.default_rng(1)
    centres = unit(rng.normal(size=(3, 512)))
    g = Gallery()
    for i, c in enumerate(centres):
        g.enroll(f"p{i}", unit(c + 0.01 * rng.normal(size=(2, 512))))
    idx, score = g.match(unit(centres[2] + 0.01 * rng.normal(size=512)))
    assert idx[0] == 2 and score[0] > 0.9


def test_gallery_save_load_roundtrip(tmp_path):
    g = Gallery()
    g.enroll("a", unit(np.ones((1, 512))))
    g.save(tmp_path / "g")
    h = Gallery.load(tmp_path / "g")
    assert h.names == ["a"]
    np.testing.assert_allclose(h.templates, g.templates)


# ------------------------------------------------------------------ metrics
def make_scores():
    best = np.array([0.9, 0.8, 0.2, 0.7, 0.1, 0.35, 0.05])
    mated = np.array([True, True, True, True, False, False, False])
    correct = np.array([True, True, True, False, False, False, False])
    return M.ProbeScores(best, correct, mated)


def test_rates_at_threshold():
    r = M.rates_at(make_scores(), tau=0.3)
    assert r["fpir"] == pytest.approx(1 / 3)  # 0.35 passes
    assert r["false_alert_rate"] == pytest.approx(1 / 4)  # 0.2 below tau
    assert r["misid_rate"] == pytest.approx(1 / 4)  # 0.7 accepted but wrong
    assert r["fnir"] == pytest.approx(0.5)


def test_tau_for_fpir_hits_target():
    rng = np.random.default_rng(0)
    nm = rng.normal(size=10_000)
    tau = M.tau_for_fpir(nm, 0.01)
    assert (nm >= tau).mean() == pytest.approx(0.01, abs=0.002)


def test_error_vs_discard_removes_lowest_quality_first():
    ps = make_scores()
    quality = np.array([5, 5, 0, 5, 5, 5, 5], float)  # the false alert has lowest quality
    edc = M.error_vs_discard(ps, quality, 0.3, np.array([0.0, 1 / 7]))
    assert edc["false_alert_rate"][0] > 0 and edc["false_alert_rate"][1] == 0


# ------------------------------------------------------------------ tracking
def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    np.testing.assert_allclose(iou_matrix(a, b)[0], [1.0, 1 / 3, 0.0], atol=1e-6)


def test_tracker_keeps_id_for_moving_face():
    tr = IoUTracker()
    first = tr.update(np.array([[0, 0, 50, 50]], float), np.array([0.9]))
    second = tr.update(np.array([[5, 0, 55, 50]], float), np.array([0.9]))
    assert first == second


def test_tracker_low_score_detection_extends_track_but_does_not_start_one():
    tr = IoUTracker(high_score=0.6)
    tid = tr.update(np.array([[0, 0, 50, 50]], float), np.array([0.9]))[0]
    assert tr.update(np.array([[2, 0, 52, 50]], float), np.array([0.4]))[0] == tid
    assert tr.update(np.array([[200, 200, 250, 250]], float), np.array([0.4]))[0] == -1


def test_alert_policy_requires_consecutive_good_unknowns():
    policy = AlertPolicy(min_unknown_frames=3, cooldown_frames=100)
    t = Track(1, np.zeros(4))
    seq = [
        Outcome.UNKNOWN,
        Outcome.LOW_QUALITY,
        Outcome.UNKNOWN,
        Outcome.KNOWN,
        Outcome.UNKNOWN,
        Outcome.UNKNOWN,
        Outcome.UNKNOWN,
        Outcome.UNKNOWN,
    ]
    fired = [policy.observe(t, o, f) for f, o in enumerate(seq)]
    # LOW_QUALITY does not reset; KNOWN does; cooldown blocks the 8th frame.
    assert fired == [False, False, False, False, False, False, True, False]


# ------------------------------------------------------------------ data
def test_degradations_are_deterministic_and_change_image():
    img = np.random.default_rng(0).integers(0, 255, (250, 250, 3), dtype=np.uint8)
    for kind in TYPES:
        d = Degradation(kind, 2, seed=7)
        a, b = apply(img, d), apply(img, d)
        assert a.shape == img.shape and np.array_equal(a, b)
        assert not np.array_equal(a, img)
    assert len(random_variants(8, np.random.default_rng(0))) == 8


def test_protocol_is_identity_disjoint():
    people = {f"k{i}": [f"k{i}/{j}.jpg" for j in range(6)] for i in range(10)}
    people |= {f"u{i}": [f"u{i}/0.jpg"] for i in range(20)}
    samples = build_protocol(people, min_images_known=4, gallery_per_id=2, seed=0)
    val = {s.identity for s in samples if s.role == "probe" and s.split == "val"}
    test = {s.identity for s in samples if s.role == "probe" and s.split == "test"}
    assert not val & test
    assert not any(s.mated for s in samples if s.identity.startswith("u"))
    s = summarize(samples)
    assert s["gallery_identities"] == 10 and s["gallery_images"] == 20
