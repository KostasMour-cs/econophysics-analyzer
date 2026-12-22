import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox


def _expanding_window_stationarity(series: np.ndarray, n_splits: int = 4) -> list:
    """Συγκρίνει μέσο, διασπορά και lag-1 συσχέτιση σε διευρυνόμενα δείγματα."""
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    N = len(x)
    if N == 0:
        return []
    intervals = []
    for i in range(1, n_splits + 1):
        end_idx = max(1, int(round(N * i / n_splits)))
        sub = x[:end_idx]
        mu = float(np.mean(sub))
        sigma = float(np.std(sub, ddof=1)) if len(sub) > 1 else float("nan")
        r1 = float(np.corrcoef(sub[:-1], sub[1:])[0, 1]) if len(sub) > 2 and np.std(sub) > 0 else float("nan")
        intervals.append({
            "interval": f"{i}ο Διάστημα (1..{end_idx})",
            "n": end_idx,
            "mean": mu,
            "std": sigma,
            "r1": r1,
        })
    return intervals


def _adf_stationarity_test(series: np.ndarray) -> dict:
    """ADF με ελέγχους εγκυρότητας· η μη απόρριψη H0 δεν αποδεικνύει μη στασιμότητα."""
    x = np.asarray(series, dtype=float)
    clean = x[np.isfinite(x)]
    empty = {
        "adf_stat": float("nan"),
        "p_value": float("nan"),
        "crit_values": {},
        "is_stationary": False,
        "status": "Δεν ήταν δυνατός ο υπολογισμός ADF",
    }
    if len(clean) < 20:
        empty["status"] = f"Ανεπαρκές δείγμα για αξιόπιστο ADF (n={len(clean)}, απαιτούνται τουλάχιστον 20)"
        return empty
    if np.ptp(clean) == 0:
        empty["status"] = "Σταθερή σειρά χωρίς διακύμανση· ο ADF δεν είναι εφαρμόσιμος"
        return empty
    try:
        res = adfuller(clean, autolag="AIC")
        p_value = float(res[1])
        return {
            "adf_stat": float(res[0]),
            "p_value": p_value,
            "crit_values": {k: float(v) for k, v in res[4].items()},
            "is_stationary": bool(p_value < 0.05),
            "status": "OK" if p_value < 0.05 else "Δεν απορρίπτεται η μηδενική υπόθεση μοναδιαίας ρίζας (5%)",
        }
    except (ValueError, np.linalg.LinAlgError) as exc:
        empty["status"] = f"ADF error: {exc}"
        return empty


def _compute_autocorrelation(series: np.ndarray, max_lag: int = 30) -> np.ndarray:
    """ACF με χειρισμό μη πεπερασμένων τιμών και σταθερών σειρών."""
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return np.array([1.0])
    x_bar = np.mean(x)
    centered = x - x_bar
    denom = float(np.sum(centered ** 2))
    lags = min(max(0, int(max_lag)), n - 1)
    r = np.full(lags + 1, np.nan, dtype=float)
    r[0] = 1.0
    if denom <= 0:
        return r
    for k in range(1, lags + 1):
        r[k] = float(np.sum(centered[k:] * centered[:-k]) / denom)
    return r


def _correlation_diagnostics(x: np.ndarray, y: np.ndarray) -> dict:
    """Pearson/Spearman συσχέτιση σε ζευγαρωμένες πεπερασμένες παρατηρήσεις."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("Οι σειρές συσχέτισης πρέπει να έχουν ίδιο μήκος.")
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    out = {
        "n": int(len(x)),
        "pearson_r": float("nan"),
        "pearson_p": float("nan"),
        "spearman_rho": float("nan"),
        "spearman_p": float("nan"),
        "ci95_pearson": (float("nan"), float("nan")),
        "status": "Ανεπαρκή ή σταθερά δεδομένα για συσχέτιση",
    }
    if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
        return out
    pr = stats.pearsonr(x, y)
    sr = stats.spearmanr(x, y)
    r = float(pr.statistic)
    if abs(r) < 1:
        z = np.arctanh(r)
        se = 1.0 / np.sqrt(len(x) - 3)
        ci = (float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se)))
    else:
        ci = (r, r)
    out.update({
        "pearson_r": r,
        "pearson_p": float(pr.pvalue),
        "spearman_rho": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
        "ci95_pearson": ci,
        "status": "OK",
    })
    return out


def _ljung_box_diagnostic(series: np.ndarray, max_lag: int = 10) -> dict:
    """Ljung–Box έλεγχος συνολικής αυτοσυσχέτισης, με προσαρμογή lag στο δείγμα."""
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    lag = min(int(max_lag), max(1, len(x) // 5), len(x) - 1)
    out = {
        "statistic": float("nan"),
        "p_value": float("nan"),
        "lag": 0,
        "is_serially_uncorrelated_5pct": None,
        "interpretation": "Ανεπαρκές δείγμα για Ljung–Box",
    }
    if len(x) < 10 or np.std(x) == 0 or lag < 1:
        return out
    try:
        result = acorr_ljungbox(x, lags=[lag], return_df=True)
        stat = float(result["lb_stat"].iloc[-1])
        pval = float(result["lb_pvalue"].iloc[-1])
        out.update({
            "statistic": stat,
            "p_value": pval,
            "lag": int(lag),
            "is_serially_uncorrelated_5pct": bool(pval >= 0.05),
            "interpretation": (
                "Απορρίπτεται η μηδενική υπόθεση μη αυτοσυσχέτισης έως το συγκεκριμένο lag (5%)"
                if pval < 0.05
                else "Δεν απορρίπτεται η μηδενική υπόθεση μη αυτοσυσχέτισης έως το συγκεκριμένο lag (5%)"
            ),
        })
    except (ValueError, np.linalg.LinAlgError):
        pass
    return out


def _compute_hurst_rs(series: np.ndarray) -> dict:
    """R/S Hurst σε στάσιμες αποδόσεις. Για μικρά δείγματα επιστρέφει μη διαθέσιμη εκτίμηση."""
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    N = len(x)
    base = {
        "H": float("nan"),
        "intercept": float("nan"),
        "r_squared": float("nan"),
        "log_n": np.array([]),
        "log_rs": np.array([]),
        "table": [],
        "regime": "Μη διαθέσιμη αξιόπιστη εκτίμηση Hurst",
        "emh_note": "Το δείγμα είναι μικρό ή ανεπαρκές για αξιόπιστη εκτίμηση μακροχρόνιας μνήμης.",
        "status": "insufficient_data",
        "n_observations": N,
    }
    if N < 64 or np.std(x) == 0:
        return base

    max_size = N // 2
    candidate_sizes = np.unique(np.floor(np.geomspace(8, max_size, num=12)).astype(int))
    log_n, log_rs, table_rows = [], [], []
    for size in candidate_sizes:
        num_blocks = N // int(size)
        if num_blocks < 2:
            continue
        rs_values = []
        for b in range(num_blocks):
            sub = x[b * size:(b + 1) * size]
            sd = float(np.std(sub, ddof=1))
            if not np.isfinite(sd) or sd <= 0:
                continue
            cumulative = np.cumsum(sub - np.mean(sub))
            R = float(np.max(cumulative) - np.min(cumulative))
            if R > 0:
                rs_values.append(R / sd)
        if rs_values:
            mean_rs = float(np.mean(rs_values))
            log_n.append(float(np.log10(size)))
            log_rs.append(float(np.log10(mean_rs)))
            table_rows.append({
                "n": int(size),
                "num_blocks": int(num_blocks),
                "rs_mean": mean_rs,
                "log_n": float(np.log10(size)),
                "log_rs": float(np.log10(mean_rs)),
            })

    if len(log_n) < 4:
        base.update({
            "status": "insufficient_scales",
            "table": table_rows,
            "emh_note": "Δεν υπάρχουν αρκετές έγκυρες κλίμακες R/S για εκτίμηση Hurst.",
        })
        return base

    slope, intercept, r_val, _, _ = stats.linregress(log_n, log_rs)
    H = float(slope)
    if H > 0.55:
        regime = "Ένδειξη θετικής μακροχρόνιας εξάρτησης (H > 0.55)"
    elif H < 0.45:
        regime = "Ένδειξη αρνητικής μακροχρόνιας εξάρτησης (H < 0.45)"
    else:
        regime = "Εκτίμηση κοντά στο 0.5 — χωρίς σαφή ένδειξη απόκλισης"

    return {
        "H": H,
        "intercept": float(intercept),
        "r_squared": float(r_val ** 2),
        "log_n": np.asarray(log_n),
        "log_rs": np.asarray(log_rs),
        "table": table_rows,
        "regime": regime,
        "emh_note": "Η R/S εκτίμηση είναι διερευνητική, ευαίσθητη στο δείγμα και δεν αποτελεί απόδειξη πρόβλεψης ή απόρριψης της EMH.",
        "status": "OK",
        "n_observations": N,
    }


def _fourier_seasonality(detrended: np.ndarray, top_k: int = 5) -> dict:
    """Διερευνητική FFT με παράθυρο Hann για επιλογή συχνοτήτων."""
    x = np.asarray(detrended, dtype=float)
    N = len(x)
    empty = {
        "s_t": np.zeros(N, dtype=float),
        "pos_freqs": np.array([]),
        "pos_power": np.array([]),
        "windowed_power": np.array([]),
        "dominant": [],
        "method": "Hann-windowed peak selection; exploratory",
    }
    if N < 8 or not np.all(np.isfinite(x)) or np.std(x) == 0:
        return empty

    window = np.hanning(N)
    coherent_gain = float(np.mean(window))
    if coherent_gain <= 0:
        return empty

    raw_fft = np.fft.rfft(x)
    windowed_fft = np.fft.rfft((x - np.mean(x)) * window)
    freqs = np.fft.rfftfreq(N, d=1.0)
    raw_power = np.abs(raw_fft) ** 2
    windowed_power = np.abs(windowed_fft) ** 2

    positive = freqs > 0
    pos_freqs = freqs[positive]
    pos_power = raw_power[positive]
    pos_windowed_power = windowed_power[positive]
    if len(pos_freqs) == 0:
        return empty

    order = np.argsort(pos_windowed_power)[::-1]
    selected_local = order[:max(1, min(int(top_k), len(order)))]
    selected_bins = np.flatnonzero(positive)[selected_local]
    filtered_rfft = np.zeros_like(raw_fft, dtype=complex)
    dominant = []
    total_selected_power = float(np.sum(pos_windowed_power[selected_local]))
    total_power = float(np.sum(pos_windowed_power))

    for idx in selected_bins:
        f = float(freqs[idx])
        period = float(1.0 / f)
        is_nyquist = (N % 2 == 0 and idx == N // 2)
        scale = 1.0 if is_nyquist else 2.0
        amp = float(scale * np.abs(raw_fft[idx]) / N)
        dominant.append({
            "freq": f,
            "period_weeks": period,
            "period_years": period / 52.0,
            "cycles_observed": float(N / period),
            "is_recurrent_candidate": bool(N / period >= 2.0),
            "amplitude": amp,
            "power": float(raw_power[idx]),
            "windowed_power": float(windowed_power[idx]),
            "windowed_power_share_pct": float(100.0 * windowed_power[idx] / total_power) if total_power > 0 else float("nan"),
        })
        filtered_rfft[idx] = raw_fft[idx]

    dominant.sort(key=lambda item: item["windowed_power"], reverse=True)
    s_t = np.fft.irfft(filtered_rfft, n=N)
    return {
        "s_t": s_t,
        "pos_freqs": pos_freqs,
        "pos_power": pos_power,
        "windowed_power": pos_windowed_power,
        "dominant": dominant,
        "method": "Hann-windowed peak selection; exploratory",
        "selected_power_share_pct": float(100.0 * total_selected_power / total_power) if total_power > 0 else float("nan"),
    }


def _build_conclusions(name, s1, s2, s3, s4, s5, s7, s8, s9, s10, s11, s12, s16, s17) -> str:
    trend_dir = "ανοδική" if s3["b"] > 0 else "καθοδική"
    stat_orig = (
        "ΣΥΜΒΑΤΗ ΜΕ ΣΤΑΣΙΜΟΤΗΤΑ"
        if s2["adf"]["is_stationary"]
        else "ΜΗ ΑΠΟΡΡΙΨΗ ΜΟΝΑΔΙΑΙΑΣ ΡΙΖΑΣ"
        if np.isfinite(s2["adf"]["p_value"])
        else "ΜΗ ΔΙΑΘΕΣΙΜΗ"
    )
    stat_diff = (
        "ΣΥΜΒΑΤΗ ΜΕ ΣΤΑΣΙΜΟΤΗΤΑ"
        if s7["adf_abs"]["is_stationary"]
        else "ΜΗ ΑΠΟΡΡΙΨΗ ΜΟΝΑΔΙΑΙΑΣ ΡΙΖΑΣ"
        if np.isfinite(s7["adf_abs"]["p_value"])
        else "ΜΗ ΔΙΑΘΕΣΙΜΗ"
    )
    stat_sma = (
        "ΣΥΜΒΑΤΗ ΜΕ ΣΤΑΣΙΜΟΤΗΤΑ"
        if s16["adf"]["is_stationary"]
        else "ΜΗ ΑΠΟΡΡΙΨΗ ΜΟΝΑΔΙΑΙΑΣ ΡΙΖΑΣ"
        if np.isfinite(s16["adf"]["p_value"])
        else "ΜΗ ΔΙΑΘΕΣΙΜΗ"
    )

    if s2["adf"]["is_stationary"]:
        stat_orig_reason = "παρότι ο μέσος όρος και η τυπική απόκλιση παρουσιάζουν τοπικές διακυμάνσεις στα διευρυνόμενα διαστήματα"
    else:
        stat_orig_reason = "καθώς ο μέσος όρος και η τυπική απόκλιση μεταβάλλονται έντονα στα διευρυνόμενα διαστήματα λόγω της τάσης"

    recurrent_components = [c for c in s4["dominant"] if c.get("is_recurrent_candidate", False)]
    dom_period = recurrent_components[0]["period_weeks"] if recurrent_components else 0.0

    kurt = s8["kurtosis_pct"]
    if not np.isfinite(kurt):
        tails_note = "δεν επιτρέπει ασφαλή αξιολόγηση της κύρτωσης λόγω ανεπαρκών/μη έγκυρων δεδομένων"
    elif kurt > 0.5:
        tails_note = "εμφανίζει θετική υπερβάλλουσα κύρτωση, ένδειξη βαρύτερων ουρών από την κανονική κατανομή (όχι απόδειξη κατανομής Lévy)"
    elif kurt < -0.5:
        tails_note = "εμφανίζει αρνητική υπερβάλλουσα κύρτωση, δηλαδή πιο επίπεδη κατανομή από την κανονική"
    else:
        tails_note = "έχει κύρτωση σχετικά κοντά στην κανονική ως προς αυτό το μέτρο· αυτό δεν αποδεικνύει κανονικότητα"

    if np.isfinite(s17["levene_p"]) and s17["levene_p"] < 0.05:
        instab_note = (
            f"παρουσιάζει στατιστικά σημαντική αστάθεια/μεταβολή διακύμανσης μεταξύ 1ου ({s17['vol_first_half']:.2f}%) "
            f"και 2ου ({s17['vol_second_half']:.2f}%) μισού (έλεγχος Levene p = {s17['levene_p']:.4f} < 0.05)"
        )
    elif np.isfinite(s17["levene_p"]):
        instab_note = (
            f"δεν παρουσιάζει στατιστικά σημαντική διαφορά διασποράς μεταξύ 1ου ({s17['vol_first_half']:.2f}%) "
            f"και 2ου ({s17['vol_second_half']:.2f}%) μισού (p = {s17['levene_p']:.4f}); αυτό δεν αποκλείει τοπικές εξάρσεις μεταβλητότητας"
        )
    else:
        instab_note = "δεν επιτρέπει αξιόπιστη σύγκριση διακύμανσης λόγω ανεπαρκών δεδομένων"

    text = f"ΣΥΝΟΛΙΚΑ ΕΠΙΣΤΗΜΟΝΙΚΑ ΣΥΜΠΕΡΑΣΜΑΤΑ ΓΙΑ ΤΗ ΧΡΟΝΟΣΕΙΡΑ: {name}\n"
    text += "=" * 78 + "\n\n"
    text += (
        f"1. Γενική Εικόνα & Τάση (Βήματα 1 & 3): Η χρονοσειρά περιλαμβάνει N = {s1['N']} εβδομαδιαίες παρατηρήσεις "
        f"(από {s1['start_val']:,.2f} σε {s1['end_val']:,.2f}, συνολική μεταβολή {s1['total_return_pct']:+.2f}%). "
        f"Η γραμμική τάση m(t) = {s3['a']:,.2f} + ({s3['b']:+.4f})·t είναι {trend_dir} (R² = {s3['r_squared']:.4f}, "
        f"p = {s3['p_value']:.4g}, 95% ΔΕ κλίσης = [{s3['slope_ci95'][0]:.4f}, {s3['slope_ci95'][1]:.4f}]). "
        f"Η στατιστική σημαντικότητα αφορά το γραμμικό μοντέλο και δεν εγγυάται προβλεπτική ισχύ.\n\n"
    )
    text += (
        f"2. Στασιμότητα & Πρώτες Διαφορές (Βήματα 2, 6 & 7): Η αρχική χρονοσειρά είναι {stat_orig} "
        f"(ADF = {s2['adf']['adf_stat']:.4f}, p-value = {s2['adf']['p_value']:.4f}), {stat_orig_reason}. "
        f"Με τη λήψη των πρώτων διαφορών ∇P(t), η τάση απαλείφεται και η νέα "
        f"χρονοσειρά αξιολογείται ως {stat_diff} (ADF = {s7['adf_abs']['adf_stat']:.4f}, p-value = {s7['adf_abs']['p_value']:.4e}).\n\n"
    )
    text += (
        f"3. Κυκλικότητα & Στοχαστικότητα (Βήματα 4 & 5): Η διερευνητική ανάλυση Fourier με παράθυρο Hann "
        f"{'εντόπισε υποψήφια επαναλαμβανόμενη συνιστώσα περίπου ' + format(dom_period, '.1f') + ' εβδομάδων (' + format(dom_period/52, '.2f') + ' έτη)' if dom_period > 0 else 'δεν εντόπισε συνιστώσα με τουλάχιστον δύο πλήρεις επαναλήψεις μέσα στο διαθέσιμο δείγμα'}, "
        f"χωρίς αυτό να αποδεικνύει πραγματική ή σταθερή εποχικότητα. Το υπόλοιπο ε(t) = P(t) - m(t) - s(t) "
        f"έχει μέσο όρο {s5['mean']:.4f}, τυπική απόκλιση σ = {s5['std']:,.2f} και κλίση υπολοίπων "
        f"{s5['residual_trend_slope']:.5f} ανά παρατήρηση (p = {s5['residual_trend_p_value']:.4f}).\n\n"
    )
    text += (
        f"4. Στατιστική Κατανομή, Διαστήματα & Κίνδυνος (Βήματα 8, 9 & 10): "
        f"Η κατανομή των εβδομαδιαίων μεταβολών (σ = {s9['sigma_abs']:,.2f} μονάδες ή {s9['sigma_pct']:.2f}%) {tails_note} "
        f"(υπερβάλλουσα κύρτωση = {s8['kurtosis_pct']:.2f}). Οι έλεγχοι κανονικότητας για τις ποσοστιαίες μεταβολές: "
        f"{s8['normality_pct']['interpretation']}. Το 95% διάστημα εμπιστοσύνης του μέσου είναι "
        f"[{s9['ci_mean_pct'][0]:.2f}%, {s9['ci_mean_pct'][1]:.2f}%], ενώ το προσεγγιστικό 95% διάστημα μελλοντικής μεταβολής "
        f"είναι [{s9['prediction_interval_pct'][0]:.2f}%, {s9['prediction_interval_pct'][1]:.2f}%] υπό υπόθεση ανεξάρτητων, όμοια κατανεμημένων παρατηρήσεων. "
        f"Το ιστορικό VaR 95% εκτιμά εβδομαδιαία ζημία {s10['var95_loss_pct']:.2f}% και το ES 95% {s10['es95_loss_pct']:.2f}%. "
        f"{s10['reliability_note']}.\n\n"
    )
    text += (
        f"5. Εκθέτης Hurst & Αυτοσυσχέτιση (Βήματα 11 & 12): "
        f"{('Η εκτίμηση Hurst στις λογαριθμικές αποδόσεις είναι H = ' + format(s11['H'], '.4f') + ' (' + s11['regime'] + '). ') if np.isfinite(s11['H']) else ('Δεν προκύπτει αξιόπιστη αριθμητική εκτίμηση Hurst (' + s11['status'] + '). ')}"
        f"{s11['emh_note']} Η αυτοσυσχέτιση r_1 της αρχικής σειράς είναι {s12['acf_P'][1]:.4f}, "
        f"ενώ στα υπόλοιπα ε(t) είναι r_1 = {s12['acf_eps'][1]:.4f} και στις λογαριθμικές αποδόσεις r_1 = {s12['acf_log_returns'][1]:.4f}. "
        f"Ο έλεγχος Ljung–Box στις αποδόσεις (lag={s12['ljung_box_log_returns']['lag']}) δίνει p = {s12['ljung_box_log_returns']['p_value']:.4g}. "
        f"Η ACF των επιπέδων τιμών ερμηνεύεται με προσοχή λόγω πιθανής μη στασιμότητας.\n\n"
    )
    text += (
        f"6. Κινητοί Μέσοι Όροι & Αστάθεια (Βήματα 15, 16 & 17): Οι κινητοί μέσοι SMA(20) και SMA(50) φιλτράρουν τον "
        f"βραχυπρόθεσμο θόρυβο· οι πρώτες διαφορές του SMA(20) είναι {stat_sma} (p-value = {s16['adf']['p_value']:.4f}). "
        f"Η ανάλυση μέσω Λωρίδων Bollinger και δείκτη ATR(14) δείχνει ότι η χρονοσειρά {instab_note}."
    )
    return text


def run_full_analysis(df: pd.DataFrame, dataset_name: str) -> dict:
    """Εκτελεί και τα 18 βήματα ανάλυσης πάνω στο καθαρισμένο DataFrame."""
    required = {"Date", "Price"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Λείπουν απαιτούμενες στήλες: {sorted(missing)}")
    if len(df) < 52:
        raise ValueError("Απαιτούνται τουλάχιστον 52 παρατηρήσεις για να εκτελεστούν συνεκτικά και τα 18 βήματα (SMA50/έλεγχοι).")
    if df["Date"].isna().any():
        raise ValueError("Η στήλη Date περιέχει κενές τιμές.")
    dates = df["Date"].values
    P = df["Price"].to_numpy(dtype=float)
    if not np.all(np.isfinite(P)):
        raise ValueError("Η στήλη Price περιέχει NaN ή άπειρες τιμές. Καθάρισε τα δεδομένα πριν την ανάλυση.")
    if np.any(P <= 0):
        raise ValueError("Οι τιμές Price πρέπει να είναι θετικές για τον υπολογισμό λογαριθμικών αποδόσεων.")
    if not df["Date"].is_monotonic_increasing:
        raise ValueError("Οι ημερομηνίες πρέπει να είναι ταξινομημένες σε αύξουσα σειρά πριν την ανάλυση.")
    N = len(P)
    t = np.arange(N, dtype=float)

    # Βήμα 1
    step1 = {
        "N": N,
        "mean": float(np.mean(P)),
        "std": float(np.std(P, ddof=1)),
        "min": float(np.min(P)),
        "max": float(np.max(P)),
        "start_val": float(P[0]),
        "end_val": float(P[-1]),
        "total_return_pct": float((P[-1] / P[0] - 1.0) * 100.0),
    }

    # Βήμα 2
    step2 = {
        "intervals": _expanding_window_stationarity(P, n_splits=4),
        "adf": _adf_stationarity_test(P),
    }

    # Βήμα 3
    trend_fit = stats.linregress(t, P)
    slope, intercept, r_val, p_val_trend = trend_fit.slope, trend_fit.intercept, trend_fit.rvalue, trend_fit.pvalue
    m_t = intercept + slope * t
    t_crit_trend = float(stats.t.ppf(0.975, df=N - 2)) if N > 2 else float("nan")
    slope_stderr = float(trend_fit.stderr) if trend_fit.stderr is not None else float("nan")
    intercept_stderr = float(trend_fit.intercept_stderr) if trend_fit.intercept_stderr is not None else float("nan")
    step3 = {
        "a": float(intercept),
        "b": float(slope),
        "r_squared": float(r_val ** 2),
        "p_value": float(p_val_trend),
        "slope_stderr": slope_stderr,
        "intercept_stderr": intercept_stderr,
        "slope_ci95": (float(slope - t_crit_trend * slope_stderr), float(slope + t_crit_trend * slope_stderr)),
        "trend_significant_5pct": bool(p_val_trend < 0.05),
        "m_t": m_t,
    }

    # Βήμα 4
    detrended = P - m_t
    step4 = _fourier_seasonality(detrended, top_k=5)
    s_t = step4["s_t"]

    # Βήμα 5
    eps_t = P - m_t - s_t
    residual_fit = stats.linregress(t, eps_t)
    step5 = {
        "eps_t": eps_t,
        "mean": float(np.mean(eps_t)),
        "std": float(np.std(eps_t, ddof=1)),
        "min": float(np.min(eps_t)),
        "max": float(np.max(eps_t)),
        "residual_trend_slope": float(residual_fit.slope),
        "residual_trend_p_value": float(residual_fit.pvalue),
        "residual_trend_r_squared": float(residual_fit.rvalue ** 2),
        "fourier_method": step4.get("method", "FFT"),
    }

    # Βήμα 6 — Απόλυτες, απλές ποσοστιαίες και λογαριθμικές αποδόσεις
    diff_abs = np.diff(P)
    diff_pct = (P[1:] / P[:-1] - 1.0) * 100.0
    log_returns_pct = np.diff(np.log(P)) * 100.0
    step6 = {
        "dates": dates[1:],
        "diff_abs": diff_abs,
        "diff_pct": diff_pct,
        "log_returns_pct": log_returns_pct,
        "mean_abs": float(np.mean(diff_abs)),
        "std_abs": float(np.std(diff_abs, ddof=1)),
        "mean_pct": float(np.mean(diff_pct)),
        "std_pct": float(np.std(diff_pct, ddof=1)),
        "mean_log_return_pct": float(np.mean(log_returns_pct)),
        "std_log_return_pct": float(np.std(log_returns_pct, ddof=1)),
    }

    # Βήμα 7
    step7 = {
        "intervals_abs": _expanding_window_stationarity(diff_abs, n_splits=4),
        "adf_abs": _adf_stationarity_test(diff_abs),
        "adf_pct": _adf_stationarity_test(diff_pct),
    }

    # Βήμα 8 — Κατανομή μεταβολών, ασυμμετρία, υπερβάλλουσα κύρτωση και έλεγχοι κανονικότητας
    counts_abs, bin_edges_abs = np.histogram(diff_abs, bins=18)
    pct_freq_abs = (counts_abs / len(diff_abs)) * 100.0
    counts_pct, bin_edges_pct = np.histogram(diff_pct, bins=18)
    pct_freq_pct = (counts_pct / len(diff_pct)) * 100.0

    def _normality_tests(values):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        result = {
            "shapiro_stat": float("nan"),
            "shapiro_p": float("nan"),
            "jarque_bera_stat": float("nan"),
            "jarque_bera_p": float("nan"),
            "interpretation": "Ανεπαρκή δεδομένα για έλεγχο κανονικότητας",
        }
        if len(values) >= 3 and np.std(values) > 0:
            shapiro_values = values if len(values) <= 5000 else values[np.linspace(0, len(values) - 1, 5000).astype(int)]
            sw = stats.shapiro(shapiro_values)
            jb = stats.jarque_bera(values)
            result.update({
                "shapiro_stat": float(sw.statistic),
                "shapiro_p": float(sw.pvalue),
                "jarque_bera_stat": float(jb.statistic),
                "jarque_bera_p": float(jb.pvalue),
                "interpretation": (
                    "Οι έλεγχοι απορρίπτουν την κανονικότητα στο 5%"
                    if sw.pvalue < 0.05 or jb.pvalue < 0.05
                    else "Οι έλεγχοι δεν απορρίπτουν την κανονικότητα στο 5%· αυτό δεν αποδεικνύει κανονικότητα"
                ),
            })
        return result

    normality_abs = _normality_tests(diff_abs)
    normality_pct = _normality_tests(diff_pct)
    step8 = {
        "counts_abs": counts_abs,
        "bin_edges_abs": bin_edges_abs,
        "pct_freq_abs": pct_freq_abs,
        "skew_abs": float(stats.skew(diff_abs, bias=False)) if len(diff_abs) > 2 else float("nan"),
        "kurtosis_abs": float(stats.kurtosis(diff_abs, fisher=True, bias=False)) if len(diff_abs) > 3 else float("nan"),
        "counts_pct": counts_pct,
        "bin_edges_pct": bin_edges_pct,
        "pct_freq_pct": pct_freq_pct,
        "skew_pct": float(stats.skew(diff_pct, bias=False)) if len(diff_pct) > 2 else float("nan"),
        "kurtosis_pct": float(stats.kurtosis(diff_pct, fisher=True, bias=False)) if len(diff_pct) > 3 else float("nan"),
        "normality_abs": normality_abs,
        "normality_pct": normality_pct,
    }

    # Βήμα 9 — Διάστημα εμπιστοσύνης του μέσου και προσεγγιστικό διάστημα μελλοντικής μεταβολής
    n_diff = len(diff_abs)
    mu_abs = float(np.mean(diff_abs))
    sigma_abs = float(np.std(diff_abs, ddof=1))
    mu_pct = float(np.mean(diff_pct))
    sigma_pct = float(np.std(diff_pct, ddof=1))
    t_95 = float(stats.t.ppf(0.975, df=n_diff - 1))
    z_95 = 1.96
    mean_ci_abs = (mu_abs - t_95 * sigma_abs / np.sqrt(n_diff), mu_abs + t_95 * sigma_abs / np.sqrt(n_diff))
    mean_ci_pct = (mu_pct - t_95 * sigma_pct / np.sqrt(n_diff), mu_pct + t_95 * sigma_pct / np.sqrt(n_diff))
    pred_t = float(stats.t.ppf(0.975, df=n_diff - 1))
    pred_half_abs = pred_t * sigma_abs * np.sqrt(1.0 + 1.0 / n_diff)
    pred_half_pct = pred_t * sigma_pct * np.sqrt(1.0 + 1.0 / n_diff)
    step9 = {
        "mu_abs": mu_abs,
        "sigma_abs": sigma_abs,
        "ci_dist_abs": (mu_abs - z_95 * sigma_abs, mu_abs + z_95 * sigma_abs),
        "ci_mean_abs": mean_ci_abs,
        "prediction_interval_abs": (mu_abs - pred_half_abs, mu_abs + pred_half_abs),
        "mu_pct": mu_pct,
        "sigma_pct": sigma_pct,
        "ci_dist_pct": (mu_pct - z_95 * sigma_pct, mu_pct + z_95 * sigma_pct),
        "ci_mean_pct": mean_ci_pct,
        "prediction_interval_pct": (mu_pct - pred_half_pct, mu_pct + pred_half_pct),
        "n": n_diff,
        "method": "t-based mean confidence interval and approximate one-step prediction interval; assumes iid observations",
    }

    # Βήμα 10 — Ιστορικό VaR και Expected Shortfall (ES), με θετικό πρόσημο ως ζημία
    q05_abs = float(np.percentile(diff_abs, 5))
    q01_abs = float(np.percentile(diff_abs, 1))
    q05_pct = float(np.percentile(diff_pct, 5))
    q01_pct = float(np.percentile(diff_pct, 1))
    losses_abs = -diff_abs
    losses_pct = -diff_pct
    var95_loss_abs = -q05_abs
    var99_loss_abs = -q01_abs
    var95_loss_pct = -q05_pct
    var99_loss_pct = -q01_pct
    tail95_abs = losses_abs[losses_abs >= var95_loss_abs]
    tail99_abs = losses_abs[losses_abs >= var99_loss_abs]
    tail95_pct = losses_pct[losses_pct >= var95_loss_pct]
    tail99_pct = losses_pct[losses_pct >= var99_loss_pct]
    step10 = {
        "var95_abs": q05_abs,
        "var99_abs": q01_abs,
        "var95_pct": q05_pct,
        "var99_pct": q01_pct,
        "var95_loss_abs": var95_loss_abs,
        "var99_loss_abs": var99_loss_abs,
        "var95_loss_pct": var95_loss_pct,
        "var99_loss_pct": var99_loss_pct,
        "es95_loss_abs": float(np.mean(tail95_abs)) if len(tail95_abs) else float("nan"),
        "es99_loss_abs": float(np.mean(tail99_abs)) if len(tail99_abs) else float("nan"),
        "es95_loss_pct": float(np.mean(tail95_pct)) if len(tail95_pct) else float("nan"),
        "es99_loss_pct": float(np.mean(tail99_pct)) if len(tail99_pct) else float("nan"),
        "n_observations": int(len(diff_pct)),
        "tail_observations_95_expected": float(0.05 * len(diff_pct)),
        "tail_observations_99_expected": float(0.01 * len(diff_pct)),
        "reliability_note": (
            "Μικρό δείγμα: τα ιστορικά VaR/ES, ιδιαίτερα στο 99%, είναι πολύ αβέβαια"
            if len(diff_pct) < 250
            else "Ιστορική εκτίμηση· η αξιοπιστία εξαρτάται από αντιπροσωπευτικό δείγμα και σταθερότητα της κατανομής"
        ),
        "method": "Historical quantile; losses are reported as positive values",
        "latest_price": float(P[-1]),
    }

    # Βήμα 11 — Hurst στις λογαριθμικές αποδόσεις
    log_returns = np.diff(np.log(P))
    step11 = _compute_hurst_rs(log_returns)

    # Βήμα 12 — ACF και συνολικός έλεγχος αυτοσυσχέτισης
    acf_returns = _compute_autocorrelation(log_returns, max_lag=30)
    acf_eps = _compute_autocorrelation(eps_t, max_lag=30)
    acf_prices = _compute_autocorrelation(P, max_lag=30)
    step12 = {
        "acf_P": acf_prices,
        "acf_eps": acf_eps,
        "acf_log_returns": acf_returns,
        "conf_bound": float(1.96 / np.sqrt(len(log_returns))),
        "conf_bound_prices": float(1.96 / np.sqrt(N)),
        "ljung_box_log_returns": _ljung_box_diagnostic(log_returns, max_lag=10),
        "ljung_box_eps": _ljung_box_diagnostic(eps_t, max_lag=10),
        "interpretation_note": (
            "Η ACF των επιπέδων τιμών μπορεί να είναι υψηλή λόγω τάσης/μη στασιμότητας. "
            "Για συμπεράσματα βραχυχρόνιας εξάρτησης προτιμώνται οι αποδόσεις και τα κατάλληλα στάσιμα υπόλοιπα."
        ),
    }

    # Βήμα 13 — Διαδοχικά υπόλοιπα ε(t) και ε(t+1)
    step13_corr = _correlation_diagnostics(eps_t[:-1], eps_t[1:])
    step13 = {
        "x_n": eps_t[:-1],
        "x_n1": eps_t[1:],
        "corr_lag1": step13_corr["pearson_r"],
        "correlation": step13_corr,
        "interpretation": "Μετρά τη γραμμική/μονοτονική σχέση μεταξύ διαδοχικών υπολοίπων· δεν αποτελεί από μόνη της απόδειξη προβλεψιμότητας.",
    }

    # Βήμα 14 — Υπόλοιπο στη χρονική στιγμή t έναντι μεταβολής τιμής στο επόμενο διάστημα (t, t+1]
    step14_corr = _correlation_diagnostics(eps_t[:-1], diff_abs)
    step14 = {
        "eps_aligned": eps_t[:-1],
        "diff_aligned": diff_abs,
        "corr_phase": step14_corr["pearson_r"],
        "correlation": step14_corr,
        "alignment": "eps_t έναντι P(t+1)-P(t): το υπόλοιπο προηγείται χρονικά της μεταβολής",
        "interpretation": "Η συσχέτιση είναι διερευνητική. Για ισχυρισμό πρόβλεψης απαιτείται έλεγχος εκτός δείγματος και αποφυγή look-ahead bias.",
    }

    # Βήμα 15 — Κινητοί Μέσοι Όροι SMA(20) και SMA(50)
    sma20 = pd.Series(P).rolling(window=20).mean().to_numpy()
    sma50 = pd.Series(P).rolling(window=50).mean().to_numpy()
    step15 = {"sma20": sma20, "sma50": sma50}

    # Βήμα 16 — Πρώτες διαφορές SMA(20) & Έλεγχος στασιμότητας
    
    # Βήμα 16 — Πρώτες διαφορές SMA(20) & Πλήρης έλεγχος στασιμότητας
    valid_sma20 = sma20[~np.isnan(sma20)]
    diff_sma20 = np.diff(valid_sma20)
    roll_win16 = min(20, max(5, len(diff_sma20) // 10))
    diff_sma20_series = pd.Series(diff_sma20)
    rolling_mean_16 = diff_sma20_series.rolling(window=roll_win16, min_periods=1).mean().to_numpy()
    rolling_std_16 = diff_sma20_series.rolling(window=roll_win16, min_periods=2).std(ddof=1).to_numpy()
    mu_16 = float(np.mean(diff_sma20)) if len(diff_sma20) > 0 else float("nan")
    std_16 = float(np.std(diff_sma20, ddof=1)) if len(diff_sma20) > 1 else float("nan")

    # 4 διακριτά (μη επικαλυπτόμενα) υποδιαστήματα Q1-Q4 για καθαρή σύγκριση μέσου & διασποράς
    sub_intervals_16 = []
    n_diff_sma = len(diff_sma20)
    for i in range(4):
        s_idx = int(round(n_diff_sma * i / 4))
        e_idx = int(round(n_diff_sma * (i + 1) / 4))
        sub = diff_sma20[s_idx:e_idx]
        if len(sub) > 0:
            sub_intervals_16.append({
                "label": f"Q{i + 1}",
                "range": f"{s_idx + 1}..{e_idx}",
                "n": int(len(sub)),
                "mean": float(np.mean(sub)),
                "std": float(np.std(sub, ddof=1)) if len(sub) > 1 else float("nan"),
            })

    step16 = {
        "dates": dates[20:],
        "diff_sma20": diff_sma20,
        "mean": mu_16,
        "std": std_16,
        "min": float(np.min(diff_sma20)) if n_diff_sma > 0 else float("nan"),
        "max": float(np.max(diff_sma20)) if n_diff_sma > 0 else float("nan"),
        "rolling_window": int(roll_win16),
        "rolling_mean": rolling_mean_16,
        "rolling_std": rolling_std_16,
        "intervals": _expanding_window_stationarity(diff_sma20, n_splits=4),
        "sub_intervals": sub_intervals_16,
        "adf": _adf_stationarity_test(diff_sma20),
    }

    # Βήμα 17 — Εκτίμηση αστάθειας συμπεριφοράς (Bollinger Bands, Wilder ATR-14 & Έλεγχος Levene)
    rolling_std20 = pd.Series(P).rolling(window=20).std(ddof=1).to_numpy()
    bb_upper = sma20 + 2.0 * rolling_std20
    bb_lower = sma20 - 2.0 * rolling_std20
    bb_bandwidth = ((bb_upper - bb_lower) / sma20) * 100.0

    has_ohlc = all(c in df.columns for c in ["High", "Low"])
    if has_ohlc:
        H_arr = df["High"].to_numpy(dtype=float)
        L_arr = df["Low"].to_numpy(dtype=float)
        tr = np.zeros(N)
        tr[0] = H_arr[0] - L_arr[0]
        for i in range(1, N):
            tr[i] = max(
                H_arr[i] - L_arr[i],
                abs(H_arr[i] - P[i - 1]),
                abs(P[i - 1] - L_arr[i]),
            )
        n_atr = 14
        atr14 = np.full(N, np.nan)
        if N >= n_atr:
            atr14[n_atr - 1] = np.mean(tr[:n_atr])
            for i in range(n_atr, N):
                atr14[i] = (atr14[i - 1] * (n_atr - 1) + tr[i]) / n_atr
        atr_pct = (atr14 / P) * 100.0
    else:
        tr, atr14, atr_pct = None, None, None

    half = len(diff_pct) // 2
    vol_first_half = float(np.std(diff_pct[:half], ddof=1)) if half > 1 else float("nan")
    vol_second_half = float(np.std(diff_pct[half:], ddof=1)) if (len(diff_pct) - half) > 1 else float("nan")
    if half > 1 and (len(diff_pct) - half) > 1:
        _, levene_p = stats.levene(diff_pct[:half], diff_pct[half:])
        levene_p = float(levene_p)
    else:
        levene_p = float("nan")

    step17 = {
        "rolling_std20": rolling_std20,
        "bb_upper": bb_upper,
        "bb_lower": bb_lower,
        "bb_bandwidth": bb_bandwidth,
        "has_ohlc": has_ohlc,
        "tr": tr,
        "atr14": atr14,
        "atr_pct": atr_pct,
        "vol_first_half": vol_first_half,
        "vol_second_half": vol_second_half,
        "levene_p": levene_p,
    }

    # Βήμα 18 — Συνολικά Επιστημονικά Συμπεράσματα
    step18 = _build_conclusions(
        dataset_name, step1, step2, step3, step4, step5,
        step7, step8, step9, step10, step11, step12, step16, step17
    )

    return {
        "dataset_name": dataset_name,
        "dates": dates,
        "P": P,
        "step1": step1,
        "step2": step2,
        "step3": step3,
        "step4": step4,
        "step5": step5,
        "step6": step6,
        "step7": step7,
        "step8": step8,
        "step9": step9,
        "step10": step10,
        "step11": step11,
        "step12": step12,
        "step13": step13,
        "step14": step14,
        "step15": step15,
        "step16": step16,
        "step17": step17,
        "step18": step18,
    }