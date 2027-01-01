import unittest
from pathlib import Path
import numpy as np
from bovifuse import (
    BoviFuse,
    ReflectHydra,
    bout_continuity,
    crossed_bootstrap,
    downsample,
    downsample_causal,
    ema_smooth,
    extract_rf_features,
    fixed_fpr_recall,
    inertial_stats,
    inject_offset,
    ranking_metrics,
    scale_arm,
    verify_all,
    with_neighbours,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class TestBoviFuse(unittest.TestCase):
    def test_eq1_unit_step_and_offset_paths(self):
        rng = np.random.default_rng(7)
        x50 = rng.standard_normal((250, 9))
        shift = np.array([0.0, 0.8, 0.0])  # +800 mG on Y
        diff_zero = (inject_offset(x50, shift, mode="constant", stage="before")
                     - inject_offset(x50, shift, mode="constant", stage="after"))[:, 7] * 1000.0
        np.testing.assert_allclose([diff_zero[0], diff_zero[-1]], [-199.90, 53.46], atol=0.01)
        np.testing.assert_allclose(diff_zero[10:-10], 0.0, atol=1e-10)

        diff_refl = (inject_offset(x50, shift, mode="reflect", stage="before")
                     - inject_offset(x50, shift, mode="reflect", stage="after"))[:, 7] * 1000.0
        np.testing.assert_allclose(diff_refl, 0.0, atol=1e-11)

    def test_eq2_reflection_hydra_offset_invariance(self):
        rng = np.random.default_rng(19)
        x = rng.standard_normal((6, 9, 125))
        x_shifted = x.copy()
        x_shifted[:, 6:9, :] += np.array([5.0, -3.5, 8.0])[None, :, None]

        hr = ReflectHydra(n_kernels=8, n_groups=64, conv_pad="reflect", seed=0).fit(x)
        np.testing.assert_allclose(hr.weights.sum(axis=-1), 0.0, atol=1e-14)
        np.testing.assert_allclose(np.abs(hr.weights).sum(axis=-1), 1.0, atol=1e-14)
        fr0 = hr.transform(x, dtype=np.float64)
        fr1 = hr.transform(x_shifted, dtype=np.float64)
        self.assertEqual(fr0.shape, (6, 4096))
        np.testing.assert_allclose(fr0, fr1, atol=1e-11)

        hz = ReflectHydra(n_kernels=8, n_groups=64, conv_pad="zero", seed=0).fit(x)
        fz0 = hz.transform(x, dtype=np.float64)
        fz1 = hz.transform(x_shifted, dtype=np.float64)
        self.assertGreater(float(np.max(np.abs(fz1 - fz0))), 0.1)

    def test_causal_downsampling_phase_parity(self):
        rng = np.random.default_rng(23)
        seg = rng.standard_normal((400, 9))
        for start in (0, 1, 27, 50, 51, 150):
            out = downsample_causal(seg[start : start + 250], seg[:start])
            self.assertEqual(out.shape, (125, 9))
        # Constant signal preserved by causal downsampling and recorded neighbours
        const = np.ones((400, 9)) * 0.42
        np.testing.assert_allclose(downsample_causal(const[50:300], const[:50]), 0.42, atol=1e-6)
        np.testing.assert_allclose(with_neighbours(const, 50), 0.42, atol=1e-6)

    def test_bovifuse_end_to_end_and_magnetic_invariance(self):
        rng = np.random.default_rng(101)
        x_tr = rng.standard_normal((36, 9, 125)).astype(np.float32)
        y_tr = np.repeat(np.arange(3), 12)
        x_tr[y_tr == 1, 0, :] += 1.5  # gravity tilt cue on acc X
        x_tr[y_tr == 2, 3:6, :] *= 2.5  # walking angular motion

        x_te = rng.standard_normal((15, 9, 125)).astype(np.float32)
        x_te_mag = x_te.copy()
        x_te_mag[:, 6:9, :] += np.array([0.8, -0.8, 0.8], dtype=np.float32)[None, :, None]

        model = BoviFuse(conv_pad="reflect", branch="all12", alpha=0.25, n_groups=16, seed=0).fit(x_tr, y_tr)
        segs = [list(range(0, 7)), list(range(7, 15))]
        s0 = model.decision_function(x_te, segments=segs)
        s1 = model.decision_function(x_te_mag, segments=segs)
        np.testing.assert_allclose(s0, s1, atol=1e-5)
        np.testing.assert_array_equal(model.predict(x_te, segments=segs), model.predict(x_te_mag, segments=segs))

    def test_inertial_stats_and_ema_reset(self):
        z = np.random.default_rng(5).standard_normal((4, 9, 125))
        for branch, width in (("none", 0), ("acc_mean", 3), ("gyro_mean", 3), ("six_mean", 6), ("six_sd", 6), ("all12", 12)):
            self.assertEqual(inertial_stats(z, branch).shape, (4, width))
        raw = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [2.0, 0.0, 0.0]])
        sm = ema_smooth(raw, segments=[[0, 1], [2, 3]], alpha=0.25)
        np.testing.assert_allclose(sm[0], raw[0])
        np.testing.assert_allclose(sm[1], 0.25 * raw[1] + 0.75 * raw[0])
        np.testing.assert_allclose(sm[2], raw[2])  # reset at new segment
        np.testing.assert_allclose(sm[3], 0.25 * raw[3] + 0.75 * raw[2])

    def test_fixed_fpr_ties_ranking_and_bout_continuity(self):
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1])
        scores = np.array([
            [0.0, 3.0, -5.0], [0.0, 3.0, -5.0], [0.0, 1.0, -5.0], [0.0, -1.0, -5.0],
            [0.0, 4.0, -5.0], [0.0, 3.0, -5.0], [0.0, 3.0, -5.0], [0.0, 2.0, -5.0], [0.0, 0.0, -5.0],
        ])
        r0 = fixed_fpr_recall(y, scores, limit=0.05)
        self.assertEqual(r0["fpr_pct"], 0.0)
        self.assertAlmostEqual(r0["recall_pct"], 20.0)
        rk = ranking_metrics(y, scores)
        self.assertAlmostEqual(rk["auroc_lying"], 65.0)

        bc = bout_continuity(np.array([1, 0, 1, 0, 0, 1, 1]), [[0, 1, 2], [3, 4], [5, 6]])
        self.assertAlmostEqual(bc["split_pct"], 100.0 / 3.0)
        self.assertAlmostEqual(bc["miss_pct"], 100.0 / 3.0)
        self.assertAlmostEqual(bc["intact_pct"], 100.0 / 3.0)

        cb = crossed_bootstrap(np.ones((5, 11)) * 2.5)
        self.assertAlmostEqual(cb["mean"], 2.5)
        self.assertEqual((cb["cows_up"], cb["seeds_up"]), (11, 5))

    def test_rf_pad9_empty_columns_and_verify_all(self):
        rng = np.random.default_rng(11)
        x = rng.standard_normal((8, 9, 125)).astype(np.float32)
        z_tr, z_ev = scale_arm(x[:4], x[4:], "pad9_global")
        ftr, fev = extract_rf_features(z_tr), extract_rf_features(z_ev)
        self.assertEqual(ftr.shape[1], 345)
        self.assertEqual(int(np.sum((ftr == 0.0).all(0) & (fev == 0.0).all(0))), 108)

        summary = verify_all(DATA_DIR)
        self.assertEqual(summary["bovifuse_10seed_lying_f1_pct"]["bovifuse"], 77.65)


if __name__ == "__main__":
    unittest.main()
