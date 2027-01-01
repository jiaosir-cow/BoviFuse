import numpy as np
from scipy.signal import resample_poly


def downsample(x, mode="reflect"):
    arr = np.asarray(x, dtype=np.float32)
    pad = "constant" if mode == "trim10" else mode
    y = resample_poly(arr, 1, 2, axis=-2, padtype=pad)
    if mode == "trim10":
        y = y[..., 10:-10, :]
    return np.ascontiguousarray(y, dtype=np.float32)


def downsample_causal(window, past=None, max_past=50):
    win = np.asarray(window, dtype=np.float64)
    n_out = win.shape[0] // 2
    if past is None or len(past) == 0:
        out = resample_poly(win, 1, 2, axis=0, padtype="reflect")[:n_out]
        return np.ascontiguousarray(out, dtype=np.float32)
    hist = np.asarray(past, dtype=np.float64)
    p = 2 * (min(max_past, len(hist)) // 2)
    buf = np.concatenate([hist[-p:], win], axis=0) if p > 0 else win
    out = resample_poly(buf, 1, 2, axis=0, padtype="reflect")[p // 2 : p // 2 + n_out]
    return np.ascontiguousarray(out, dtype=np.float32)


def with_neighbours(segment, start, win=250, half=50):
    if start < 0 or start + win > len(segment):
        raise ValueError("segment must cover the full window")
    left = 2 * (min(start, half) // 2)
    end = min(start + win + half, len(segment))
    out = resample_poly(segment[start - left : end], 1, 2, axis=0, padtype="reflect")
    return np.ascontiguousarray(out[left // 2 : left // 2 + win // 2], dtype=np.float32)


def prepare(train, test, mode="reflect"):
    a = np.ascontiguousarray(downsample(train, mode).transpose(0, 2, 1), dtype=np.float32)
    b = np.ascontiguousarray(downsample(test, mode).transpose(0, 2, 1), dtype=np.float32)
    mu = a.mean((0, 2), keepdims=True)
    sd = np.maximum(a.std((0, 2), keepdims=True), np.float32(1e-6))
    return (a - mu) / sd, (b - mu) / sd


def _wnorm(z):
    zc = z - z.mean(axis=2, keepdims=True)
    return (zc / np.sqrt(np.mean(zc * zc, axis=2, keepdims=True) + np.float32(1e-5))).astype(np.float32)


def scale_arm(x_tr, x_ev, arm):
    xtr = np.asarray(x_tr, dtype=np.float32)
    xev = np.asarray(x_ev, dtype=np.float32)
    mu = xtr.mean((0, 2), keepdims=True)
    sd = np.maximum(xtr.std((0, 2), keepdims=True), np.float32(1e-6))
    head, tail = arm.split("_", 1)
    if head not in ("six", "pad9", "nine") or tail not in ("global", "window", "hybrid", "mag_demean", "mag_scale"):
        raise ValueError(f"unsupported arm: {arm}")

    def apply(x):
        z = ((x - mu) / sd).astype(np.float32)
        if head == "six":
            return np.ascontiguousarray(_wnorm(z[:, :6, :]) if tail == "window" else z[:, :6, :])
        if head == "pad9":
            out = np.zeros_like(z)
            out[:, :6, :] = _wnorm(z[:, :6, :]) if tail == "window" else z[:, :6, :]
            return np.ascontiguousarray(out)
        if tail == "window":
            return np.ascontiguousarray(_wnorm(z))
        if tail == "hybrid":
            z[:, 6:9, :] = _wnorm(z[:, 6:9, :])
        elif tail == "mag_demean":
            z[:, 6:9, :] -= z[:, 6:9, :].mean(axis=2, keepdims=True)
        elif tail == "mag_scale":
            z[:, 6:9, :] /= np.maximum(z[:, 6:9, :].std(axis=2, keepdims=True), np.float32(0.05))
        return np.ascontiguousarray(z)

    return apply(xtr), apply(xev)


def inject_offset(x50, offset_g, mode="reflect", stage="before", channels=(6, 7, 8)):
    arr = np.asarray(x50, dtype=np.float64)
    shift = np.asarray(offset_g, dtype=np.float64)
    ch = list(channels)
    if stage == "before":
        pert = arr.copy()
        pert[..., ch] += shift
        out = resample_poly(pert, 1, 2, axis=-2, padtype=mode)
    elif stage == "after":
        out = resample_poly(arr, 1, 2, axis=-2, padtype=mode)
        out[..., ch] += shift
    else:
        raise ValueError(f"unsupported stage: {stage}")
    return np.ascontiguousarray(out, dtype=np.float64)


def inject_sinusoid(x50, amplitude_g, direction, period_s, phase=0.0, fs=50.0, t0=0.0, channels=(6, 7, 8)):
    pert = np.array(x50, dtype=np.float64, copy=True)
    n_t = pert.shape[-2]
    t = t0 + np.arange(n_t, dtype=np.float64) / fs
    u = np.asarray(direction, dtype=np.float64)
    wave = float(amplitude_g) * np.sin(2.0 * np.pi * t / float(period_s) + float(phase))
    pert[..., list(channels)] += wave[..., :, None] * u
    return pert


def mag_perturb(x, mode, seed=0):
    out = np.array(x, dtype=np.float32, copy=True)
    rng = np.random.default_rng(seed)
    if mode == "circ_shift":
        for i, s in enumerate(rng.integers(1, out.shape[2], size=len(out))):
            out[i, 6:9, :] = np.roll(out[i, 6:9, :], int(s), axis=1)
    elif mode == "shuffle":
        out[:, 6:9, :] = out[rng.permutation(len(out)), 6:9, :]
    else:
        raise ValueError(f"unsupported perturbation: {mode}")
    return out


def spectral_metrics(x, fs=25.0, quiet_thr=0.05):
    arr = np.asarray(x, dtype=np.float64)
    xc = arr - arr.mean(axis=2, keepdims=True)
    t = arr.shape[2]
    psd = np.abs(np.fft.rfft(xc, axis=2)) ** 2
    psd[:, :, 0] = 0.0
    psd[:, :, 1 : (-1 if t % 2 == 0 else None)] *= 2.0
    ps = psd.sum(axis=1) / (t * t)
    tot = np.maximum(ps.sum(axis=1), 1e-18)
    fr = np.fft.rfftfreq(t, d=1.0 / fs)
    en = np.sum(xc * xc, axis=1)
    etot = np.maximum(en.sum(axis=1), 1e-18)
    sd = arr.std(axis=2)
    rms = np.sqrt(np.mean(sd * sd, axis=1))
    return {
        "ac_power_med": float(np.median(tot)),
        "band_02_08_pct": float(100.0 * np.median(ps[:, (fr >= 0.2) & (fr < 0.8)].sum(1) / tot)),
        "band_08_30_pct": float(100.0 * np.median(ps[:, (fr >= 0.8) & (fr < 3.0)].sum(1) / tot)),
        "band_ge30_pct": float(100.0 * np.median(ps[:, fr >= 3.0].sum(1) / tot)),
        "sample0_pct": float(100.0 * np.median(en[:, 0] / etot)),
        "edge10_pct": float(100.0 * np.median((en[:, :10].sum(1) + en[:, -10:].sum(1)) / etot)),
        "quiet_axes_pct": float(100.0 * np.mean(sd < quiet_thr)),
        "quiet_windows_n": int(np.sum(rms < quiet_thr)),
        "quiet_windows_pct": float(100.0 * np.mean(rms < quiet_thr)),
    }


def oneway_eta2(values, groups):
    y = np.asarray(values, dtype=np.float64)
    g = np.asarray(groups)
    grand = y.mean(axis=0)
    ss_bet = sum(np.sum(g == k) * (y[g == k].mean(axis=0) - grand) ** 2 for k in np.unique(g))
    return float(100.0 * np.mean(ss_bet / np.maximum(np.sum((y - grand) ** 2, axis=0), 1e-18)))
