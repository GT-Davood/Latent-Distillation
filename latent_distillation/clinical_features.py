"""Clinical features of the latent targets: voltage criteria (PTB-XL) and standard ECG measurements (CSN)."""
import numpy as np
from scipy import signal as sp

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD = {name: i for i, name in enumerate(LEADS)}

VOLTAGE_CRITERIA = ["sokolow_lyon", "cornell", "log_peak_to_peak"]


def voltage_criteria(ecg):
    """Sokolow-Lyon index, Cornell voltage and log total peak-to-peak amplitude of a (time, 12) record in mV."""
    top, bottom = np.percentile(ecg, 99.5, axis=0), np.percentile(ecg, 0.5, axis=0)
    sokolow_lyon = -bottom[LEAD["V1"]] + max(top[LEAD["V5"]], top[LEAD["V6"]])
    cornell = top[LEAD["aVL"]] - bottom[LEAD["V3"]]
    return np.array([sokolow_lyon, cornell, np.log((top - bottom).sum())])


# ---------------------------------------------------------------------------------------------------------------------
# ECG measurements on the 500 Hz signal
# ---------------------------------------------------------------------------------------------------------------------
FS = 500
INDEPENDENT = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
IND = [LEAD[name] for name in INDEPENDENT]
T_INVERSION_LEADS = ["I", "II", "aVF", "V3", "V4", "V5", "V6"]
Q_WAVE_LEADS = {"inf": ["II", "III", "aVF"], "lat": ["I", "aVL", "V5", "V6"], "ant": ["V2", "V3", "V4"]}

RATE = ["log_hr", "brady", "tachy"]
RHYTHM = ["rr_cv", "rr_irr", "rmssd_n", "ectopy", "n_prem", "morph_dissim", "frac_atyp"]
P_WAVE = ["p_amp_ii", "p_cons", "p_resid"]
INTERVALS = ["pr", "pr_long", "pr_short", "qrs_d", "qrs_wide", "qtc", "qtc_long", "upstroke"]
TERMINAL_QRS = ["term_v1", "term_i", "term_v6", "area_v1", "area_v6"]
AXIS = ["ax_cos", "ax_sin", "lad", "rad"]
REPOLARIZATION = ["tax_cos", "tax_sin", "qrst_frontal", "qrst_spatial"]
QRS_VOLTAGE = ["log_limb_max", "log_prec_max", "lowv_limb", "lowv_prec", "log_p2p_sum"]
ST_LEVEL = [f"st_{lead}" for lead in INDEPENDENT]
T_AMPLITUDE = [f"t_{lead}" for lead in INDEPENDENT] + ["n_tinv"]
Q_WAVE = ["qw_inf", "qw_lat", "qw_ant", "qr_inf", "qr_lat", "qr_ant"]
DEMOGRAPHICS = ["age", "sex"]
MEASUREMENTS = (RATE + RHYTHM + P_WAVE + INTERVALS + TERMINAL_QRS + AXIS + REPOLARIZATION + QRS_VOLTAGE + ST_LEVEL
                + T_AMPLITUDE + Q_WAVE + DEMOGRAPHICS)

# Measurements to which the definition of each CSN-5 superclass refers
CLASS_MASKS = {
    "CD": ["pr", "pr_long", "pr_short", "qrs_d", "qrs_wide", "upstroke"] + TERMINAL_QRS,
    "AR": RATE + ["rr_cv", "rr_irr", "rmssd_n"] + P_WAVE,
    "STTA": ST_LEVEL + T_AMPLITUDE + ["qrst_frontal", "qrst_spatial", "qtc", "qtc_long"],
    "OA": AXIS + ["log_limb_max", "log_prec_max", "lowv_limb", "lowv_prec"] + Q_WAVE
          + ["ectopy", "n_prem", "morph_dissim", "pr_long"],
    "NORM": ["brady", "tachy", "rr_irr", "p_cons", "pr_long", "qrs_wide", "lad", "rad", "lowv_limb", "qtc_long",
             "n_tinv", "qrst_spatial", "ectopy"],
}

# Leads from which each measurement is computed; it is undefined if one of them is flat
SOURCE_LEADS = {
    "term_v1": ["V1"], "area_v1": ["V1"], "term_i": ["I"], "term_v6": ["V6"], "area_v6": ["V6"],
    **{name: ["I", "aVF"] for name in AXIS + ["tax_cos", "tax_sin", "qrst_frontal"]},
    "qrst_spatial": INDEPENDENT, "log_limb_max": LEADS[:6], "lowv_limb": LEADS[:6], "log_prec_max": LEADS[6:],
    "lowv_prec": LEADS[6:], "log_p2p_sum": LEADS, "n_tinv": T_INVERSION_LEADS, "p_resid": ["II", "V1"],
    **{f"{wave}_{lead}": [lead] for wave in ("st", "t") for lead in INDEPENDENT},
    **{f"{kind}_{group}": leads for group, leads in Q_WAVE_LEADS.items() for kind in ("qw", "qr")},
    **{name: ["II"] for name in ("p_amp_ii", "p_cons", "pr", "pr_long", "pr_short")},
}

# Regression from the leads I, II, V1-V6 to the orthogonal leads X, Y, Z (Kors et al., 1990)
KORS = np.array([[0.38, -0.07, -0.13, 0.05, -0.01, 0.14, 0.06, 0.54],
                 [-0.07, 0.93, 0.06, -0.02, -0.05, 0.06, -0.17, 0.13],
                 [0.11, -0.23, -0.43, -0.06, -0.14, -0.20, -0.11, 0.31]])

HIGHPASS = sp.butter(2, 0.5, "highpass", fs=FS, output="sos")
LOWPASS = sp.butter(4, 40.0, "lowpass", fs=FS, output="sos")
QRS_BAND = sp.butter(2, (5.0, 25.0), "bandpass", fs=FS, output="sos")


def samples(seconds):
    return int(seconds * FS)


def milliseconds(n):
    return 1000.0 * n / FS


BEFORE, AFTER = samples(0.30), samples(0.55)        # window of a beat around its QRS peak


def measure(ecg):
    """Measurements of a (time, 12) record in mV at 500 Hz, except age and sex; NaN where undefined."""
    f = dict.fromkeys(MEASUREMENTS, np.nan)
    ecg = ecg.astype(np.float64)
    flat = {LEADS[i] for i in np.flatnonzero(np.ptp(ecg, axis=0) < 1e-3)}
    if len(flat) > 6:
        return f
    ecg = sp.sosfiltfilt(LOWPASS, sp.sosfiltfilt(HIGHPASS, ecg, axis=0), axis=0)
    peaks = detect_qrs(ecg)
    if len(peaks) < 3:
        return f
    rr = np.median(np.diff(peaks) / FS)
    f.update(rhythm(peaks))

    inside = peaks[(peaks >= BEFORE) & (peaks + AFTER <= len(ecg))]
    if len(inside) < 2:
        return f
    beats = np.stack([ecg[p - BEFORE:p + AFTER] for p in inside])
    beats, similarity = dominant_beats(beats)
    f.update(morph_dissim=1.0 - similarity.min(), frac_atyp=(similarity < 0.90).mean())

    beat = np.median(beats, axis=0)
    onset, offset, upstroke = qrs_bounds(beat)
    isoelectric = beat[onset - samples(0.02):onset - samples(0.004)].mean(0)
    referenced = beat - isoelectric
    f.update(upstroke=upstroke)
    f.update(depolarization(referenced, onset, offset))
    repolarization, t_end = st_t(referenced, onset, offset, rr)
    f.update(repolarization)
    f.update(p_wave(referenced, beat, beats, onset, t_end - rr * FS))

    for name, leads in SOURCE_LEADS.items():
        if flat.intersection(leads):
            f[name] = np.nan
    return f


def detect_qrs(ecg):
    """Sample indices of the QRS energy peaks."""
    band = sp.sosfiltfilt(QRS_BAND, ecg, axis=0)
    energy = (np.diff(band, axis=0, prepend=band[:1]) ** 2).sum(1)
    width = samples(0.10)
    envelope = np.convolve(energy, np.ones(width) / width, mode="same")
    peaks, _ = sp.find_peaks(envelope, distance=samples(0.20))
    if len(peaks) < 2:
        return peaks
    heights = envelope[peaks]
    largest = np.sort(heights)[-max(3, len(heights) // 4):]
    peaks = peaks[heights >= 0.25 * np.median(largest)]
    kept = [peaks[0]]
    for p in peaks[1:]:
        if p - kept[-1] < samples(0.36):            # one of two close peaks may be a T wave
            if envelope[p] < 0.5 * envelope[kept[-1]]:
                continue
            if envelope[kept[-1]] < 0.5 * envelope[p]:
                kept[-1] = p
                continue
        kept.append(p)
    return np.asarray(kept)


def rhythm(peaks):
    rr = np.diff(peaks) / FS
    median = np.median(rr)
    hr = 60.0 / median
    return dict(
        log_hr=np.log(hr), brady=max(0.0, 60.0 - hr), tachy=max(0.0, hr - 100.0),
        rr_cv=rr.std() / rr.mean(),
        rr_irr=np.median(np.abs(np.diff(rr))) / median,
        rmssd_n=np.sqrt(np.mean(np.diff(rr) ** 2)) / median,
        n_prem=(1.0 - rr / median > 0.15).sum(),
        # premature beat followed by a pause
        ectopy=max(0.0, np.max(np.minimum(1.0 - rr[:-1] / median, rr[1:] / median - 1.0))))


def correlation(rows, reference):
    rows, reference = rows - rows.mean(1, keepdims=True), reference - reference.mean()
    return rows @ reference / (np.linalg.norm(rows, axis=1) * np.linalg.norm(reference) + 1e-12)


def dominant_beats(beats):
    """The beats whose QRS complex correlates with the median QRS complex, and the correlation of every beat."""
    qrs = slice(BEFORE - samples(0.06), BEFORE + samples(0.06))
    similarity = correlation(beats[:, qrs].reshape(len(beats), -1), np.median(beats, axis=0)[qrs].ravel())
    keep = similarity >= 0.90
    if keep.sum() < 2:
        keep = similarity >= np.sort(similarity)[-2]
    return beats[keep], similarity


def qrs_bounds(beat):
    """QRS onset, offset (samples) and upstroke time (ms), from the spatial velocity of the independent leads."""
    velocity = np.sqrt((np.gradient(beat, axis=0)[:, IND] ** 2).sum(1))
    velocity = np.convolve(velocity, np.ones(5) / 5, mode="same")
    start = BEFORE - samples(0.06)
    peak = start + np.argmax(velocity[start:BEFORE + samples(0.06)])
    floor = np.percentile(velocity, 5)
    quiet = velocity < floor + 0.10 * (velocity[peak] - floor)
    run = samples(0.016)
    onset, offset = peak - samples(0.05), peak + samples(0.06)      # used if no quiet run is found
    for i in range(peak, max(peak - samples(0.15), run), -1):
        if quiet[i - run:i].all():
            onset = i
            break
    for i in range(peak, min(peak + samples(0.20), len(beat) - run)):
        if quiet[i:i + run].all():
            offset = i
            break
    upstroke = np.argmax(velocity[onset:peak + 1] >= 0.5 * velocity[peak]) if peak > onset else 0
    return onset, offset, milliseconds(upstroke)


def qrs_area(beat, onset, offset):
    """Area of the QRS complex in every lead (mV ms)."""
    return beat[onset:offset].sum(0) / FS * 1000.0


def frontal_axis(area):
    """Axis in the frontal plane, in degrees."""
    return np.degrees(np.arctan2(area[LEAD["aVF"]], area[LEAD["I"]]))


def depolarization(beat, onset, offset):
    """QRS duration, terminal deflection, axis, voltage and Q waves."""
    qrs = beat[onset:offset]
    top, bottom = qrs.max(0), qrs.min(0)
    amplitude = top - bottom
    area = qrs_area(beat, onset, offset)
    terminal = beat[max(onset, offset - samples(0.04)):offset].mean(0)
    duration = milliseconds(offset - onset)
    axis = frontal_axis(area)
    limb, precordial = max(amplitude[:6].max(), 1e-3), max(amplitude[6:].max(), 1e-3)
    f = dict(
        qrs_d=duration, qrs_wide=max(0.0, duration - 110.0),
        term_v1=terminal[LEAD["V1"]], term_i=terminal[LEAD["I"]], term_v6=terminal[LEAD["V6"]],
        area_v1=area[LEAD["V1"]], area_v6=area[LEAD["V6"]],
        ax_cos=np.cos(np.radians(axis)), ax_sin=np.sin(np.radians(axis)),
        # ramps of left axis deviation from -15 degrees and right axis deviation from +75 degrees
        lad=np.clip(-15.0 - axis, 0.0, 75.0) if axis >= -90 else 75.0,
        rad=np.clip(axis - 75.0, 0.0, 105.0) if axis >= -90 else 105.0,
        log_limb_max=np.log(limb), log_prec_max=np.log(precordial),
        lowv_limb=max(0.0, np.log(0.5) - np.log(limb)), lowv_prec=max(0.0, np.log(1.0) - np.log(precordial)),
        log_p2p_sum=np.log(max(amplitude.sum(), 1e-3)))
    for group, leads in Q_WAVE_LEADS.items():
        widths, depths = zip(*[q_wave(qrs[:, LEAD[lead]]) for lead in leads])
        f[f"qw_{group}"], f[f"qr_{group}"] = max(widths), max(depths)
    return f


def q_wave(qrs):
    """Width (ms) and relative depth of the negative deflection before the R wave of one lead."""
    above = np.flatnonzero(qrs > 0.05)
    before_r = qrs[:above[0]] if len(above) else qrs
    depth = -before_r.min() if len(before_r) else 0.0
    if depth < 0.05:
        return 0.0, 0.0
    return milliseconds((before_r < -0.025).sum()), depth / (depth + max(qrs.max(), 0.0) + 1e-3)


def st_t(beat, onset, offset, rr):
    """ST level, T wave, QT interval and repolarization axes; also the end of the T wave (samples)."""
    f, last = {}, len(beat) - 1
    st = offset + samples(0.06)
    f.update({f"st_{lead}": beat[min(st, last), LEAD[lead]] for lead in INDEPENDENT})
    stop = min(last, BEFORE + int((rr - 0.10) * FS), offset + samples(0.45))
    if stop - st < samples(0.04):
        return f, -np.inf
    peak = st + np.argmax(np.sqrt((beat[st:stop, IND] ** 2).sum(1)))
    f.update({f"t_{lead}": beat[peak, LEAD[lead]] for lead in INDEPENDENT})
    f["n_tinv"] = sum(beat[peak, LEAD[lead]] < -0.1 for lead in T_INVERSION_LEADS)

    # end of the T wave: tangent at the steepest descent of the dominant lead
    lead = IND[np.argmax(np.abs(beat[peak, IND]))]
    wave = beat[:, lead] * np.sign(beat[peak, lead])
    slope = np.gradient(wave)
    limit = min(peak + samples(0.25), BEFORE + int((rr - 0.12) * FS), last)
    if limit - peak < 3:
        return f, -np.inf
    steepest = peak + np.argmin(slope[peak:limit])
    t_end = steepest - wave[steepest] / slope[steepest] if slope[steepest] < 0 else peak + 0.08 * FS
    t_end = np.clip(t_end, peak, limit + 0.02 * FS)
    qtc = milliseconds(t_end - onset) / np.sqrt(rr)                 # Bazett
    f.update(qtc=qtc, qtc_long=max(0.0, qtc - 450.0))

    end = int(round(min(t_end, last)))
    if end > offset + 2:
        qrs_axis, t_axis = frontal_axis(qrs_area(beat, onset, offset)), frontal_axis(beat[offset:end].sum(0))
        xyz = beat[:, IND] @ KORS.T
        q, t = xyz[onset:offset].sum(0), xyz[offset:end].sum(0)
        cosine = q @ t / (np.linalg.norm(q) * np.linalg.norm(t) + 1e-12)
        f.update(tax_cos=np.cos(np.radians(t_axis)), tax_sin=np.sin(np.radians(t_axis)),
                 qrst_frontal=abs((qrs_axis - t_axis + 180.0) % 360.0 - 180.0),
                 qrst_spatial=np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    return f, t_end


def p_wave(beat, raw_beat, raw_beats, onset, previous_t_end):
    """P-wave amplitude, PR interval and beat-to-beat consistency, before the QRS onset."""
    f = {}
    start = int(max(0, onset - samples(0.30), previous_t_end + samples(0.02)))
    stop = onset - samples(0.01)
    if stop - start < samples(0.06):
        return f
    ii, v1 = LEAD["II"], LEAD["V1"]
    wave = beat[start:stop, ii]
    wave = wave - np.linspace(wave[:5].mean(), wave[-5:].mean(), len(wave))
    peak = np.argmax(np.abs(wave))
    amplitude = wave[peak]
    f["p_amp_ii"] = amplitude
    if abs(amplitude) >= 0.04:
        below = np.flatnonzero(np.abs(wave[:peak + 1]) < 0.25 * abs(amplitude))
        p_onset = start + (below[-1] if len(below) else max(0, peak - samples(0.05)))
        pr = milliseconds(onset - p_onset)
        f.update(pr=pr, pr_long=max(0.0, pr - 200.0), pr_short=max(0.0, 120.0 - pr))
    f["p_cons"] = np.median(correlation(raw_beats[:, start:stop, ii], raw_beat[start:stop, ii]))
    residual = raw_beats[:, start:stop][:, :, [ii, v1]] - raw_beat[start:stop, [ii, v1]]
    f["p_resid"] = np.log(np.sqrt(np.mean(residual ** 2)) + 1e-3)
    return f
