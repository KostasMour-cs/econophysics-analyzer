import numpy as np
import pandas as pd
import matplotlib.dates as mdates
from scipy import stats
from matplotlib.figure import Figure


def _format_date_axis(ax):
    """Μορφοποιεί καθαρά τις ημερομηνίες στον άξονα Χ."""
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=12))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    for label in ax.get_xticklabels():
        label.set_rotation(25)
        label.set_horizontalalignment("right")

def plot_step(fig: Figure, step_num: int, res: dict) -> None:
    """
    Σχεδιάζει το διάγραμμα για το επιλεγμένο βήμα (1..18) πάνω στο δοθέν Matplotlib Figure.
    """
    fig.clear()
    name = res["dataset_name"]
    dates = pd.to_datetime(res["dates"])
    P = res["P"]

    # --- ΒΗΜΑ 1: Γραφική παράσταση αρχικής χρονοσειράς ---
    if step_num == 1:
        ax = fig.add_subplot(111)
        ax.plot(dates, P, color="#1f77b4", linewidth=1.6, label="Τιμή Κλεισίματος P(t)")
        ax.axhline(res["step1"]["mean"], color="#d62728", linestyle="--", linewidth=1.1,
                   label=f"Μέσος Όρος = {res['step1']['mean']:,.2f}")
        ax.set_title(f"Βήμα 1: Αρχική Χρονοσειρά — {name}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Χρόνος (Εβδομάδες)")
        ax.set_ylabel("Τιμή Δείκτη P(t)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best")
        _format_date_axis(ax)

    # --- ΒΗΜΑ 2: Έλεγχος στασιμότητας αρχικής χρονοσειράς (Διευρυνόμενα διαστήματα) ---
    # --- ΒΗΜΑ 2: Έλεγχος στασιμότητας αρχικής χρονοσειράς (Διευρυνόμενα διαστήματα) ---
    elif step_num == 2:
        intervals = res["step2"]["intervals"]
        labels = [it["interval"].split(" ")[0] + " (" + str(it["n"]) + ")" for it in intervals]
        means = [it["mean"] for it in intervals]
        stds = [it["std"] for it in intervals]

        ax1 = fig.add_subplot(121)
        bars1 = ax1.bar(labels, means, color="#2b5c8f", alpha=0.85, width=0.55)
        span_m = max(means) - min(means)
        if min(means) > 0 and span_m > 0 and min(means) > 2.0 * span_m:
            y_min = min(means) - 0.25 * span_m
            y_max = max(means) + 0.20 * span_m
        else:
            y_min = min(0.0, min(means) * 1.1)
            y_max = max(means) * 1.15
        ax1.set_ylim(y_min, y_max)
        for b in bars1:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + (y_max - y_min) * 0.015,
                     f"{h:,.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax1.set_title("Μέσος Όρος (μ) ανά Διευρυνόμενο Διάστημα", fontsize=10, fontweight="bold")
        ax1.set_ylabel("Μέσος Όρος P(t)")
        ax1.grid(True, axis="y", linestyle=":", alpha=0.6)

        ax2 = fig.add_subplot(122)
        bars2 = ax2.bar(labels, stds, color="#e07b39", alpha=0.85, width=0.55)
        ax2.set_ylim(0, max(stds) * 1.15)
        for b in bars2:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + max(stds) * 0.015,
                     f"{h:,.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax2.set_title("Τυπική Απόκλιση (σ) ανά Διευρυνόμενο Διάστημα", fontsize=10, fontweight="bold")
        ax2.set_ylabel("Τυπική Απόκλιση σ")
        ax2.grid(True, axis="y", linestyle=":", alpha=0.6)

        stat_txt = "ΣΤΑΣΙΜΗ" if res["step2"]["adf"]["is_stationary"] else "ΜΗ ΣΤΑΣΙΜΗ"
        fig.suptitle(
            f"Βήμα 2: Έλεγχος Στασιμότητας Αρχικής Σειράς (Παρ. 3.4) — {stat_txt} (ADF p={res['step2']['adf']['p_value']:.4f})",
            fontsize=11, fontweight="bold"
        )

    # --- ΒΗΜΑ 3: Υπολογισμός συνάρτησης τάσης m(t) = a + b*t ---
    elif step_num == 3:
        s3 = res["step3"]
        ax = fig.add_subplot(111)
        ax.plot(dates, P, color="#1f77b4", alpha=0.75, linewidth=1.3, label="Αρχική Χρονοσειρά P(t)")
        ax.plot(dates, s3["m_t"], color="#d62728", linewidth=2.2,
                label=f"Γραμμική Τάση m(t) = {s3['a']:,.2f} + ({s3['b']:+.4f})·t  (R²={s3['r_squared']:.3f})")
        ax.set_title(f"Βήμα 3: Υπολογισμός Συνάρτησης Τάσης m(t) — {name}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Χρόνος (Εβδομάδες)")
        ax.set_ylabel("Τιμή / Τάση")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best")
        _format_date_axis(ax)

    # --- ΒΗΜΑ 4: Συνάρτηση κυκλικότητας / εποχικότητας s(t) & Φάσμα Fourier ---
    elif step_num == 4:
        s4 = res["step4"]
        detrended = res["P"] - res["step3"]["m_t"]

        ax1 = fig.add_subplot(2, 1, 1)
        ax1.plot(dates, detrended, color="#7f7f7f", alpha=0.55, linewidth=1.0, label="Απο-τασικοποιημένη σειρά P(t) - m(t)")
        ax1.plot(dates, s4["s_t"], color="#2ca02c", linewidth=2.0, label="Κυκλικότητα / Εποχικότητα s(t) (FFT)")
        ax1.axhline(0, color="black", linestyle="--", linewidth=0.8)
        ax1.set_title(f"Βήμα 4: Συνάρτηση Κυκλικότητας s(t) & Φάσμα Ισχύος Fourier — {name}", fontsize=10.5, fontweight="bold")
        ax1.set_ylabel("Αποκλίσεις από Τάση")
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend(loc="upper right", fontsize=8.5)
        _format_date_axis(ax1)

        ax2 = fig.add_subplot(2, 1, 2)
        pos_freqs = s4["pos_freqs"]
        pos_power = s4["pos_power"]
        ax2.stem(pos_freqs, pos_power, linefmt="#1f77b4", markerfmt=" ", basefmt="k-")

        dom = s4["dominant"]
        if dom:
            top_f = [c["freq"] for c in dom]
            top_p = [c["power"] for c in dom]
            ax2.scatter(top_f, top_p, color="#d62728", s=45, zorder=5, label="Κυρίαρχες Συχνότητες")
            for idx, c in enumerate(dom[:3], 1):
                ax2.annotate(
                    f"#{idx}: T={c['period_weeks']:.1f} εβδ.",
                    xy=(c["freq"], c["power"]),
                    xytext=(c["freq"] + 0.015, c["power"] * 0.85),
                    fontsize=8,
                    fontweight="bold",
                    color="#b22222",
                    arrowprops=dict(arrowstyle="->", color="#b22222", lw=0.8),
                )

        ax2.set_title("Φάσμα Ισχύος Fourier (Periodogram: Ισχύς ως προς τη Συχνότητα f)", fontsize=9.5, fontweight="bold")
        ax2.set_xlabel("Συχνότητα f (κύκλοι / εβδομάδα)  [Περίοδος T = 1/f]")
        ax2.set_ylabel("Φασματική Ισχύς")
        ax2.set_xlim(0, 0.5)
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend(loc="upper right", fontsize=8.5)

    # --- ΒΗΜΑ 5: Χρονοσειρά στοχαστικότητας ε(t) = P(t) - m(t) - s(t) ---
    elif step_num == 5:
        eps_t = res["step5"]["eps_t"]
        ax = fig.add_subplot(111)
        ax.plot(dates, eps_t, color="#8c564b", linewidth=1.3, label="Στοχαστικότητα ε(t) = P(t) - m(t) - s(t)")
        ax.axhline(0, color="black", linestyle="--", linewidth=1.0)
        ax.axhline(2 * res["step5"]["std"], color="gray", linestyle=":", label="±2σ")
        ax.axhline(-2 * res["step5"]["std"], color="gray", linestyle=":")
        ax.set_title(f"Βήμα 5: Χρονοσειρά Στοχαστικότητας ε(t) — {name}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Χρόνος (Εβδομάδες)")
        ax.set_ylabel("Υπόλοιπα ε(t)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best")
        _format_date_axis(ax)

    # --- ΒΗΜΑ 6: Πρώτες διαφορές (Απόλυτες ∇P & Ποσοστιαίες DP%) ---
    elif step_num == 6:
        s6 = res["step6"]
        d_dates = pd.to_datetime(s6["dates"])

        ax1 = fig.add_subplot(211)
        ax1.plot(d_dates, s6["diff_abs"], color="#1f77b4", linewidth=1.1, label="Απόλυτες Πρώτες Διαφορές ∇P(t) = P(t+1) - P(t)")
        ax1.axhline(0, color="black", linestyle="--", linewidth=0.8)
        ax1.set_title(f"Βήμα 6: Πρώτες Διαφορές Αρχικής Χρονοσειράς — {name}", fontsize=11, fontweight="bold")
        ax1.set_ylabel("∇P(t)")
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend(loc="best")
        _format_date_axis(ax1)

        ax2 = fig.add_subplot(212)
        ax2.plot(d_dates, s6["diff_pct"], color="#ff7f0e", linewidth=1.1, label="Ποσοστιαίες Μεταβολές DP(t) = [P(t+1)/P(t) - 1] (%)")
        ax2.axhline(0, color="black", linestyle="--", linewidth=0.8)
        ax2.set_xlabel("Χρόνος (Εβδομάδες)")
        ax2.set_ylabel("DP (%)")
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend(loc="best")
        _format_date_axis(ax2)

    # --- ΒΗΜΑ 7: Έλεγχος στασιμότητας των πρώτων διαφορών ---
    elif step_num == 7:
        intervals = res["step7"]["intervals_abs"]
        labels = [it["interval"].split(" ")[0] + " (" + str(it["n"]) + ")" for it in intervals]
        means = [it["mean"] for it in intervals]
        stds = [it["std"] for it in intervals]

        ax1 = fig.add_subplot(121)
        ax1.bar(labels, means, color="#2ca02c", alpha=0.85)
        ax1.axhline(0, color="black", linewidth=0.8)
        ax1.set_title("Μέσος Όρος (μ) ∇P(t) ανά Διάστημα", fontsize=10, fontweight="bold")
        ax1.set_ylabel("Μέσος Όρος ∇P(t)")
        ax1.grid(True, axis="y", linestyle=":", alpha=0.6)

        ax2 = fig.add_subplot(122)
        ax2.bar(labels, stds, color="#17becf", alpha=0.85)
        ax2.set_title("Τυπική Απόκλιση (σ) ∇P(t) ανά Διάστημα", fontsize=10, fontweight="bold")
        ax2.set_ylabel("Τυπική Απόκλιση σ")
        ax2.grid(True, axis="y", linestyle=":", alpha=0.6)

        stat_txt = "ΣΤΑΣΙΜΗ" if res["step7"]["adf_abs"]["is_stationary"] else "ΜΗ ΣΤΑΣΙΜΗ"
        fig.suptitle(
            f"Βήμα 7: Έλεγχος Στασιμότητας Πρώτων Διαφορών — {stat_txt} (ADF p={res['step7']['adf_abs']['p_value']:.2e})",
            fontsize=11, fontweight="bold"
        )

    # --- ΒΗΜΑ 8: Ποσοστιαία κατανομή συχνοτήτων πρώτων διαφορών vs Gauss ---
    elif step_num == 8:
        diff_abs = res["step6"]["diff_abs"]
        diff_pct = res["step6"]["diff_pct"]

        ax1 = fig.add_subplot(121)
        weights_abs = np.ones_like(diff_abs) / len(diff_abs) * 100.0
        counts_a, bins_a, _ = ax1.hist(diff_abs, bins=18, weights=weights_abs, color="#4c72b0", edgecolor="white", alpha=0.8, label="Εμπειρική (%)")
        x_a = np.linspace(diff_abs.min(), diff_abs.max(), 200)
        bin_w_a = bins_a[1] - bins_a[0]
        gauss_a = stats.norm.pdf(x_a, np.mean(diff_abs), np.std(diff_abs, ddof=1)) * bin_w_a * 100.0
        ax1.plot(x_a, gauss_a, color="#d62728", linewidth=2, label="Κατανομή Gauss")
        ax1.set_title("Κατανομή Απόλυτων Διαφορών ∇P(t)", fontsize=10, fontweight="bold")
        ax1.set_xlabel("∇P(t)")
        ax1.set_ylabel("Ποσοστό Συχνότητας (%)")
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend(loc="best")

        ax2 = fig.add_subplot(122)
        weights_pct = np.ones_like(diff_pct) / len(diff_pct) * 100.0
        counts_p, bins_p, _ = ax2.hist(diff_pct, bins=18, weights=weights_pct, color="#dd8452", edgecolor="white", alpha=0.8, label="Εμπειρική (%)")
        x_p = np.linspace(diff_pct.min(), diff_pct.max(), 200)
        bin_w_p = bins_p[1] - bins_p[0]
        gauss_p = stats.norm.pdf(x_p, np.mean(diff_pct), np.std(diff_pct, ddof=1)) * bin_w_p * 100.0
        ax2.plot(x_p, gauss_p, color="#d62728", linewidth=2, label="Κατανομή Gauss")
        ax2.set_title("Κατανομή Ποσοστιαίων Μεταβολών DP(%)", fontsize=10, fontweight="bold")
        ax2.set_xlabel("Μεταβολή (%)")
        ax2.set_ylabel("Ποσοστό Συχνότητας (%)")
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend(loc="best")

        fig.suptitle(f"Βήμα 8: Ποσοστιαία Κατανομή Συχνοτήτων Πρώτων Διαφορών — {name}", fontsize=11, fontweight="bold")

    # --- ΒΗΜΑ 9: Τυπική απόκλιση & Διάστημα Εμπιστοσύνης 95% (α = 5%) ---
    elif step_num == 9:
        s9 = res["step9"]
        diff_abs = res["step6"]["diff_abs"]
        n = len(diff_abs)
        mu = s9["mu_abs"]
        sd = s9["sigma_abs"]
        se = sd / np.sqrt(n)
        ci_pred = s9["ci_dist_abs"]
        ci_mean = s9["ci_mean_abs"]
        emp_q25, emp_q975 = np.percentile(diff_abs, [2.5, 97.5])
        outside_mask = (diff_abs < ci_pred[0]) | (diff_abs > ci_pred[1])
        pct_outside = np.mean(outside_mask) * 100.0

        # Πάνω γράφημα: Εμπειρικό Ιστόγραμμα + Κανονική Κατανομή + Ουρές 2.5%
        ax1 = fig.add_subplot(2, 1, 1)
        ax1.hist(diff_abs, bins=30, density=True, color="#aec7e8", edgecolor="#1f77b4", alpha=0.65,
                 label="Εμπειρική Κατανομή Δεδομένων ∇P(t)")

        x_min = min(diff_abs.min(), ci_pred[0]) - 1.5
        x_max = max(diff_abs.max(), ci_pred[1]) + 1.5
        x = np.linspace(x_min, x_max, 500)
        pdf = stats.norm.pdf(x, mu, sd)
        ax1.plot(x, pdf, color="#1f77b4", linewidth=2.0,
                 label=f"Θεωρητική Κανονική N(μ={mu:.2f}, σ={sd:.2f})")

        x_mid = x[(x >= ci_pred[0]) & (x <= ci_pred[1])]
        ax1.fill_between(x_mid, stats.norm.pdf(x_mid, mu, sd), color="#2ca02c", alpha=0.22,
                         label=f"95% Διάστημα Πρόβλεψης (μ ± 1.96σ): [{ci_pred[0]:.2f}, {ci_pred[1]:.2f}]")

        x_left = x[x <= ci_pred[0]]
        x_right = x[x >= ci_pred[1]]
        ax1.fill_between(x_left, stats.norm.pdf(x_left, mu, sd), color="#d62728", alpha=0.35,
                         label="Κρίσιμες Ουρές (α/2 = 2.5% εκατέρωθεν)")
        ax1.fill_between(x_right, stats.norm.pdf(x_right, mu, sd), color="#d62728", alpha=0.35)

        ax1.axvline(mu, color="black", linestyle=":", linewidth=1.2, label=f"Δειγματικός Μέσος μ = {mu:.2f}")
        ax1.axvline(ci_pred[0], color="#d62728", linestyle="--", linewidth=1.3)
        ax1.axvline(ci_pred[1], color="#d62728", linestyle="--", linewidth=1.3)
        ax1.axvline(emp_q25, color="#ff7f0e", linestyle="-.", linewidth=1.3,
                    label=f"Εμπειρικό 95% (2.5%–97.5%): [{emp_q25:.2f}, {emp_q975:.2f}]")
        ax1.axvline(emp_q975, color="#ff7f0e", linestyle="-.", linewidth=1.3)

        ax1.text(
            0.015, 0.84,
            f"Εκτός ±1.96σ: {outside_mask.sum()}/{n} ({pct_outside:.1f}% vs 5.0% θεωρ.)\n"
            f"Εύρος τιμών: [{diff_abs.min():.2f}, +{diff_abs.max():.2f}]",
            transform=ax1.transAxes, fontsize=8,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="#cccccc"),
        )

        ax1.set_title(f"Βήμα 9: Τυπική Απόκλιση & Διάστημα Εμπιστοσύνης (α = 5%) — {name}", fontsize=10.5, fontweight="bold")
        ax1.set_ylabel("Πυκνότητα Πιθανότητας")
        ax1.set_xlabel("Πρώτες Διαφορές ∇P(t)")
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend(loc="upper right", fontsize=7.5)

        # Κάτω γράφημα: Zoom στο 95% Διάστημα Εμπιστοσύνης του Μέσου Όρου μ
        ax2 = fig.add_subplot(2, 1, 2)
        x_zoom = np.linspace(mu - 4 * se, mu + 4 * se, 400)
        pdf_mean = stats.t.pdf((x_zoom - mu) / se, df=n - 1) / se
        ax2.plot(x_zoom, pdf_mean, color="#9467bd", linewidth=2.0,
                 label=f"Κατανομή Δειγματικού Μέσου (SE = σ/√N = {se:.3f})")
        x_m_mid = x_zoom[(x_zoom >= ci_mean[0]) & (x_zoom <= ci_mean[1])]
        ax2.fill_between(x_m_mid, stats.t.pdf((x_m_mid - mu) / se, df=n - 1) / se, color="#9467bd", alpha=0.25,
                         label=f"95% ΔΕ Μέσου Όρου (μ ± 1.96·σ/√N): [{ci_mean[0]:.3f}, {ci_mean[1]:.3f}]")
        ax2.axvline(mu, color="black", linestyle=":", linewidth=1.2, label=f"Μέσος μ = {mu:.3f}")
        ax2.axvline(0, color="#2ca02c", linestyle="--", linewidth=1.2, label="Αναφορά 0 (Μηδενική μέση μεταβολή)")
        ax2.axvline(ci_mean[0], color="#d62728", linestyle="--", linewidth=1.2)
        ax2.axvline(ci_mean[1], color="#d62728", linestyle="--", linewidth=1.2)

        ax2.set_title("Μεγέθυνση: 95% Διάστημα Εμπιστοσύνης του Μέσου Όρου μ", fontsize=9.5, fontweight="bold")
        ax2.set_xlabel("Μέση Μεταβολή μ")
        ax2.set_ylabel("Πυκνότητα")
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend(loc="upper right", fontsize=7.5)

   # --- ΒΗΜΑ 10: Ιστορική Τιμή σε Κίνδυνο (Value at Risk - VaR & ES) ---
    elif step_num == 10:
        s10 = res["step10"]
        diff_pct = res["step6"]["diff_pct"]
        d_dates = pd.to_datetime(res["step6"]["dates"])
        var95 = s10["var95_pct"]
        var99 = s10["var99_pct"]
        es95 = float(diff_pct[diff_pct <= var95].mean())
        mu, sd = float(np.mean(diff_pct)), float(np.std(diff_pct, ddof=1))
        param_var95 = mu - 1.645 * sd

        # Πάνω γράφημα: Ιστόγραμμα με χρωματισμένες ουρές κινδύνου + ES 95% + Gauss
        ax1 = fig.add_subplot(2, 1, 1)
        counts, bins, patches = ax1.hist(
            diff_pct, bins=24, color="#6baed6", edgecolor="white", alpha=0.85,
            label="Εβδομαδιαίες Αποδόσεις (%)"
        )
        for patch, left_e, right_e in zip(patches, bins[:-1], bins[1:]):
            mid = 0.5 * (left_e + right_e)
            if mid <= var99:
                patch.set_facecolor("#7f0000")
                patch.set_alpha(0.85)
            elif mid <= var95:
                patch.set_facecolor("#d62728")
                patch.set_alpha(0.75)

        x = np.linspace(diff_pct.min() - 1.0, diff_pct.max() + 1.0, 400)
        bin_w = bins[1] - bins[0]
        ax1.plot(
            x, stats.norm.pdf(x, mu, sd) * len(diff_pct) * bin_w,
            color="#1f77b4", linestyle="-.", linewidth=1.4,
            label=f"Κανονική Προσέγγιση (Παραμ. VaR 95%: {param_var95:.2f}%)"
        )

        ax1.axvline(var95, color="#d62728", linewidth=2.1, linestyle="--",
                    label=f"Ιστορικό VaR 95% (α=5%): {var95:.2f}% ({s10['var95_abs']:,.2f} μον.)")
        ax1.axvline(es95, color="#ff7f0e", linewidth=2.0, linestyle=":",
                    label=f"Expected Shortfall ES 95%: {es95:.2f}%")
        ax1.axvline(var99, color="#7f0000", linewidth=2.1, linestyle="--",
                    label=f"Ιστορικό VaR 99% (α=1%): {var99:.2f}% ({s10['var99_abs']:,.2f} μον.)")
        ax1.axvspan(diff_pct.min() - 1.0, var95, color="#d62728", alpha=0.08,
                    label="Περιοχή Ζημιών Ουράς (Χειρότερο 5%)")

        breach95 = diff_pct <= var95
        ax1.text(
            0.015, 0.80,
            f"Υπερβάσεις VaR 95%: {breach95.sum()}/{len(diff_pct)} εβδ.\n"
            f"Χειρότερη εβδομάδα: {diff_pct.min():.2f}%",
            transform=ax1.transAxes, fontsize=8,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.88, edgecolor="#cccccc"),
        )

        ax1.set_title(f"Βήμα 10: Ιστορική Τιμή σε Κίνδυνο (VaR) & Expected Shortfall (ES) — {name}", fontsize=10.5, fontweight="bold")
        ax1.set_xlabel("Εβδομαδιαία Μεταβολή (%)")
        ax1.set_ylabel("Συχνότητα")
        ax1.set_xlim(diff_pct.min() - 0.8, diff_pct.max() + 0.8)
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend(loc="upper right", fontsize=7.5)

        # Κάτω γράφημα: Χρονικός εντοπισμός υπερβάσεων VaR (Backtesting)
        ax2 = fig.add_subplot(2, 1, 2)
        ax2.plot(d_dates, diff_pct, color="#4c72b0", linewidth=1.0, alpha=0.8, label="Εβδομαδιαία Απόδοση DP(t) (%)")
        ax2.axhline(0, color="black", linewidth=0.8, linestyle=":")
        ax2.axhline(var95, color="#d62728", linewidth=1.5, linestyle="--", label=f"Όριο VaR 95% ({var95:.2f}%)")
        ax2.axhline(var99, color="#7f0000", linewidth=1.4, linestyle=":", label=f"Όριο VaR 99% ({var99:.2f}%)")
        ax2.scatter(d_dates[breach95], diff_pct[breach95], color="#d62728", s=34, zorder=5,
                    label=f"Υπερβάσεις VaR 95% ({breach95.sum()} γεγονότα)")

        ax2.set_title("Χρονικός Εντοπισμός Ακραίων Ζημιών (Υπερβάσεις VaR)", fontsize=9.5, fontweight="bold")
        ax2.set_ylabel("Μεταβολή (%)")
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend(loc="lower right", fontsize=7.5)
        _format_date_axis(ax2)

        # Πάνω γράφημα: Ιστόγραμμα με χρωματισμένες ουρές κινδύνου + ES 95% + Gauss
        ax1 = fig.add_subplot(2, 1, 1)
        counts, bins, patches = ax1.hist(
            diff_pct, bins=24, color="#6baed6", edgecolor="white", alpha=0.85,
            label="Εβδομαδιαίες Αποδόσεις (%)"
        )
        for patch, left_e, right_e in zip(patches, bins[:-1], bins[1:]):
            mid = 0.5 * (left_e + right_e)
            if mid <= var99:
                patch.set_facecolor("#7f0000")
                patch.set_alpha(0.85)
            elif mid <= var95:
                patch.set_facecolor("#d62728")
                patch.set_alpha(0.75)

        x = np.linspace(diff_pct.min() - 1.0, diff_pct.max() + 1.0, 400)
        bin_w = bins[1] - bins[0]
        ax1.plot(
            x, stats.norm.pdf(x, mu, sd) * len(diff_pct) * bin_w,
            color="#1f77b4", linestyle="-.", linewidth=1.4,
            label=f"Κανονική Προσέγγιση (Παραμ. VaR 95%: {param_var95:.2f}%)"
        )

        ax1.axvline(var95, color="#d62728", linewidth=2.1, linestyle="--",
                    label=f"Ιστορικό VaR 95% (α=5%): {var95:.2f}% ({s10['var95_abs']:,.2f} μον.)")
        ax1.axvline(es95, color="#ff7f0e", linewidth=2.0, linestyle=":",
                    label=f"Expected Shortfall ES 95%: {es95:.2f}%")
        ax1.axvline(var99, color="#7f0000", linewidth=2.1, linestyle="--",
                    label=f"Ιστορικό VaR 99% (α=1%): {var99:.2f}% ({s10['var99_abs']:,.2f} μον.)")
        ax1.axvspan(diff_pct.min() - 1.0, var95, color="#d62728", alpha=0.08,
                    label="Περιοχή Ζημιών Ουράς (Χειρότερο 5%)")

        breach95 = diff_pct <= var95
        ax1.text(
            0.015, 0.80,
            f"Υπερβάσεις VaR 95%: {breach95.sum()}/{len(diff_pct)} εβδ.\n"
            f"Χειρότερη εβδομάδα: {diff_pct.min():.2f}%",
            transform=ax1.transAxes, fontsize=8,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.88, edgecolor="#cccccc"),
        )

        ax1.set_title(f"Βήμα 10: Ιστορική Τιμή σε Κίνδυνο (VaR) & Expected Shortfall (ES) — {name}", fontsize=10.5, fontweight="bold")
        ax1.set_xlabel("Εβδομαδιαία Μεταβολή (%)")
        ax1.set_ylabel("Συχνότητα")
        ax1.set_xlim(diff_pct.min() - 0.8, diff_pct.max() + 0.8)
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend(loc="upper right", fontsize=7.5)

        # Κάτω γράφημα: Χρονικός εντοπισμός υπερβάσεων VaR (Backtesting)
        ax2 = fig.add_subplot(2, 1, 2)
        ax2.plot(d_dates, diff_pct, color="#4c72b0", linewidth=1.0, alpha=0.8, label="Εβδομαδιαία Απόδοση DP(t) (%)")
        ax2.axhline(0, color="black", linewidth=0.8, linestyle=":")
        ax2.axhline(var95, color="#d62728", linewidth=1.5, linestyle="--", label=f"Όριο VaR 95% ({var95:.2f}%)")
        ax2.axhline(var99, color="#7f0000", linewidth=1.4, linestyle=":", label=f"Όριο VaR 99% ({var99:.2f}%)")
        ax2.scatter(d_dates[breach95], diff_pct[breach95], color="#d62728", s=34, zorder=5,
                    label=f"Υπερβάσεις VaR 95% ({breach95.sum()} γεγονότα)")

        ax2.set_title("Χρονικός Εντοπισμός Ακραίων Ζημιών (Υπερβάσεις VaR)", fontsize=9.5, fontweight="bold")
        ax2.set_ylabel("Μεταβολή (%)")
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend(loc="lower right", fontsize=7.5)
        _format_date_axis(ax2)

    # --- ΒΗΜΑ 11: Εκτίμηση Εκθέτη Hurst (R/S Analysis) ---
    elif step_num == 11:
        s11 = res["step11"]
        ax = fig.add_subplot(111)
        ax.scatter(s11["log_n"], s11["log_rs"], color="#d62728", s=65, zorder=5, label="Εμπειρικά Σημεία (log n, log R/S)")
        fit_line = s11["intercept"] + s11["H"] * s11["log_n"]
        ax.plot(s11["log_n"], fit_line, color="#1f77b4", linewidth=2.2,
                label=f"Ευθεία Ελαχ. Τετραγώνων: Κλίση H = {s11['H']:.4f} (R²={s11['r_squared']:.3f})")
        ref_line = s11["intercept"] + 0.5 * s11["log_n"]
        ax.plot(s11["log_n"], ref_line, color="gray", linestyle="--", linewidth=1.3, label="Αναφορά Τυχαίας Κίνησης (H = 0.50)")
        ax.set_title(f"Βήμα 11: Εκτίμηση Εκθέτη Hurst (Μέθοδος R/S, Παρ. 4.2) — {name}", fontsize=11, fontweight="bold")
        ax.set_xlabel("log(n) — Μέγεθος Υποδιαστήματος")
        ax.set_ylabel("log(R/S) — Κανονικοποιημένο Εύρος")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best")

    # --- ΒΗΜΑ 12: Συντελεστής Αυτοσυσχέτισης r_k για P(t) και ε(t) ---
    elif step_num == 12:
        s12 = res["step12"]
        lags = np.arange(len(s12["acf_P"]))
        cb = s12["conf_bound"]

        ax1 = fig.add_subplot(121)
        ax1.bar(lags, s12["acf_P"], color="#1f77b4", width=0.6)
        ax1.axhline(cb, color="#d62728", linestyle="--", linewidth=1, label="Όρια 95% (±1.96/√N)")
        ax1.axhline(-cb, color="#d62728", linestyle="--", linewidth=1)
        ax1.set_title("Αυτοσυσχέτιση r_k Αρχικής P(t)", fontsize=10, fontweight="bold")
        ax1.set_xlabel("Υστέρηση k (Lags)")
        ax1.set_ylabel("r_k")
        ax1.set_ylim(-0.5, 1.08)
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend(loc="best")

        ax2 = fig.add_subplot(122)
        ax2.bar(lags, s12["acf_eps"], color="#2ca02c", width=0.6)
        ax2.axhline(cb, color="#d62728", linestyle="--", linewidth=1, label="Όρια 95% (±1.96/√N)")
        ax2.axhline(-cb, color="#d62728", linestyle="--", linewidth=1)
        ax2.set_title("Αυτοσυσχέτιση r_k Στοχαστικότητας ε(t)", fontsize=10, fontweight="bold")
        ax2.set_xlabel("Υστέρηση k (Lags)")
        ax2.set_ylabel("r_k")
        ax2.set_ylim(-0.5, 1.08)
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend(loc="best")

        fig.suptitle(f"Βήμα 12: Συντελεστής Αυτοσυσχέτισης (Παρ. 3.5) — {name}", fontsize=11, fontweight="bold")

    # --- ΒΗΜΑ 13: Διάγραμμα X_{n+1} vs X_n στη στοχαστικότητα ε(t) ---
    elif step_num == 13:
        s13 = res["step13"]
        ax = fig.add_subplot(111)
        ax.scatter(s13["x_n"], s13["x_n1"], color="#9467bd", alpha=0.7, edgecolors="k", linewidths=0.4)
        ax.axhline(0, color="gray", linestyle=":", linewidth=0.9)
        ax.axvline(0, color="gray", linestyle=":", linewidth=0.9)
        ax.set_title(
            f"Βήμα 13: Διάγραμμα Επιστροφής ε(n+1) ως προς ε(n) (r = {s13['corr_lag1']:.3f}) — {name}",
            fontsize=11, fontweight="bold"
        )
        ax.set_xlabel("Στοχαστικότητα ε(n)")
        ax.set_ylabel("Στοχαστικότητα ε(n+1)")
        ax.grid(True, linestyle=":", alpha=0.6)

    # --- ΒΗΜΑ 14: Φασικό Πορτραίτο ε(t) με τις Πρώτες Διαφορές ∇P(t) ---
    elif step_num == 14:
        s14 = res["step14"]
        ax = fig.add_subplot(111)
        ax.plot(s14["eps_aligned"], s14["diff_aligned"], color="#1f77b4", alpha=0.45, linewidth=0.9)
        sc = ax.scatter(
            s14["eps_aligned"], s14["diff_aligned"],
            c=np.arange(len(s14["eps_aligned"])), cmap="viridis", s=28, zorder=4
        )
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label("Χρονική Εξέλιξη (Εβδομάδα t)")
        ax.axhline(0, color="gray", linestyle=":", linewidth=0.8)
        ax.axvline(0, color="gray", linestyle=":", linewidth=0.8)
        ax.set_title(
            f"Βήμα 14: Φασικό Πορτραίτο (ε(t), ∇P(t)) (Παρ. 3.7β) — {name}",
            fontsize=11, fontweight="bold"
        )
        ax.set_xlabel("Στοχαστικότητα ε(t)")
        ax.set_ylabel("Πρώτες Διαφορές ∇P(t)")
        ax.grid(True, linestyle=":", alpha=0.6)

    # --- ΒΗΜΑ 15: Κινητοί Μέσοι Όροι SMA(20) και SMA(50) ---
    elif step_num == 15:
        s15 = res["step15"]
        ax = fig.add_subplot(111)
        ax.plot(dates, P, color="#7f7f7f", alpha=0.6, linewidth=1.2, label="Αρχική Τιμή P(t)")
        ax.plot(dates, s15["sma20"], color="#1f77b4", linewidth=1.9, label="Κινητός Μ.Ο. SMA(20)")
        ax.plot(dates, s15["sma50"], color="#d62728", linewidth=2.1, label="Κινητός Μ.Ο. SMA(50)")
        ax.set_title(f"Βήμα 15: Κινητοί Μέσοι Όροι SMA(20) & SMA(50) (Παρ. 4.12) — {name}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Χρόνος (Εβδομάδες)")
        ax.set_ylabel("Τιμή / SMA")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best")
        _format_date_axis(ax)

    # --- ΒΗΜΑ 16: Πρώτες διαφορές του SMA(20) & Έλεγχος στασιμότητας ---
    # --- ΒΗΜΑ 16: Πρώτες διαφορές του SMA(20) & Πλήρης Έλεγχος Στασιμότητας ---
    elif step_num == 16:
        s16 = res["step16"]
        d_dates = pd.to_datetime(s16["dates"])
        y = s16["diff_sma20"]
        mu = s16["mean"]
        sd = s16["std"]
        r_win = s16["rolling_window"]
        r_mean = s16["rolling_mean"]
        sub_ints = s16["sub_intervals"]
        adf = s16["adf"]

        # Πάνω γράφημα: Χρονοσειρά ∇SMA(20) + Συνολικός Μ.Ο. + Rolling Mean + Ζώνη ±2σ
        ax1 = fig.add_subplot(2, 1, 1)
        ax1.plot(d_dates, y, color="#2ca02c", linewidth=1.2, alpha=0.85, label="Πρώτες Διαφορές ∇SMA(20)")
        ax1.plot(d_dates, r_mean, color="#1f77b4", linewidth=2.0, label=f"Κυλιόμενος Μ.Ο. ({r_win} εβδ.)")
        ax1.axhline(mu, color="#d62728", linestyle="--", linewidth=1.5, label=f"Συνολικός Μ.Ο. μ = {mu:.2f}")
        ax1.axhline(0, color="black", linestyle=":", linewidth=0.9, label="Αναφορά 0")
        ax1.fill_between(
            d_dates, mu - 2 * sd, mu + 2 * sd, color="#2ca02c", alpha=0.10,
            label=f"Ζώνη μ ± 2σ ([{mu - 2 * sd:.1f}, {mu + 2 * sd:.1f}])"
        )
        stat_txt = "ΣΤΑΣΙΜΗ" if adf["is_stationary"] else "ΜΗ ΣΤΑΣΙΜΗ"
        ax1.set_title(
            f"Βήμα 16: Στασιμότητα ∇SMA(20) — {stat_txt} (ADF={adf['adf_stat']:.3f}, p={adf['p_value']:.4f})",
            fontsize=11, fontweight="bold"
        )
        ax1.set_ylabel("∇SMA(20)")
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend(loc="upper left", fontsize=7.5, ncol=3)
        _format_date_axis(ax1)

        # Κάτω αριστερά: Μέσος Όρος (μ) ανά υποδιάστημα Q1–Q4
        labels = [f"{it['label']} (n={it['n']})" for it in sub_ints]
        means = [it["mean"] for it in sub_ints]
        stds = [it["std"] for it in sub_ints]

        ax2 = fig.add_subplot(2, 2, 3)
        bars_m = ax2.bar(labels, means, color="#2b5c8f", alpha=0.85, width=0.55)
        ax2.axhline(mu, color="#d62728", linestyle="--", linewidth=1.2, label=f"Ολικός μ = {mu:.2f}")
        ax2.axhline(0, color="black", linewidth=0.7)
        y_span_m = max(abs(m) for m in means) if means else 1.0
        ax2.set_ylim(min(0.0, min(means) - 0.25 * y_span_m), max(0.0, max(means) + 0.30 * y_span_m))
        for b in bars_m:
            h = b.get_height()
            offset = 0.04 * y_span_m if h >= 0 else -0.04 * y_span_m
            va = "bottom" if h >= 0 else "top"
            ax2.text(b.get_x() + b.get_width() / 2, h + offset, f"{h:.1f}",
                     ha="center", va=va, fontsize=8, fontweight="bold")
        ax2.set_title("Μέσος Όρος (μ) ανά Υποδιάστημα Q1–Q4", fontsize=9.5, fontweight="bold")
        ax2.set_ylabel("Μέσος Όρος ∇SMA(20)")
        ax2.grid(True, axis="y", linestyle=":", alpha=0.6)
        ax2.legend(loc="best", fontsize=7.5)

        # Κάτω δεξιά: Τυπική Απόκλιση (σ) ανά υποδιάστημα Q1–Q4
        ax3 = fig.add_subplot(2, 2, 4)
        bars_s = ax3.bar(labels, stds, color="#e07b39", alpha=0.85, width=0.55)
        ax3.axhline(sd, color="#d62728", linestyle="--", linewidth=1.2, label=f"Ολική σ = {sd:.2f}")
        ax3.set_ylim(0, max(stds) * 1.25 if stds else 1.0)
        for b in bars_s:
            h = b.get_height()
            ax3.text(b.get_x() + b.get_width() / 2, h + max(stds) * 0.025, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax3.set_title("Τυπική Απόκλιση (σ) ανά Υποδιάστημα Q1–Q4", fontsize=9.5, fontweight="bold")
        ax3.set_ylabel("Τυπική Απόκλιση σ")
        ax3.grid(True, axis="y", linestyle=":", alpha=0.6)
        ax3.legend(loc="best", fontsize=7.5)
    # --- ΒΗΜΑ 17: Εκτίμηση αστάθειας συμπεριφοράς (Bollinger Bands & ATR-14) ---
    elif step_num == 17:
        s17 = res["step17"]
        ax1 = fig.add_subplot(211)
        ax1.plot(dates, P, color="#1f77b4", linewidth=1.3, label="Τιμή P(t)")
        ax1.plot(dates, res["step15"]["sma20"], color="#d62728", linewidth=1.3, label="Μέση Γραμμή SMA(20)")
        ax1.plot(dates, s17["bb_upper"], color="#2ca02c", linestyle="--", linewidth=1.0, label="Άνω Λωρίδα (+2σ)")
        ax1.plot(dates, s17["bb_lower"], color="#2ca02c", linestyle="--", linewidth=1.0, label="Κάτω Λωρίδα (-2σ)")
        ax1.fill_between(dates, s17["bb_lower"], s17["bb_upper"], color="#2ca02c", alpha=0.12)
        ax1.set_title(f"Βήμα 17: Εκτίμηση Αστάθειας — Λωρίδες Bollinger & Δείκτης ATR(14) — {name}", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Τιμή / Bollinger")
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend(loc="best", fontsize=8)
        _format_date_axis(ax1)

        ax2 = fig.add_subplot(212)
        if s17["has_ohlc"] and s17["atr14"] is not None:
            ax2.plot(dates, s17["atr14"], color="#9467bd", linewidth=1.6, label="Average True Range ATR(14) (Παρ. 4.8)")
            ax2.set_ylabel("ATR(14)")
        else:
            ax2.plot(dates, s17["rolling_std20"], color="#9467bd", linewidth=1.6, label="Κυλιόμενη Τυπική Απόκλιση σ(20)")
            ax2.set_ylabel("σ(20)")
        ax2.set_xlabel("Χρόνος (Εβδομάδες)")
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend(loc="best")
        _format_date_axis(ax2)

    # --- ΒΗΜΑ 18: Συνοπτική Οπτική Σύνοψη Βασικών Συνιστωσών ---
    elif step_num == 18:
        ax1 = fig.add_subplot(221)
        ax1.plot(dates, P, color="#1f77b4", linewidth=1.2, label="P(t)")
        ax1.plot(dates, res["step3"]["m_t"], color="#d62728", linewidth=1.5, label="Τάση m(t)")
        ax1.set_title("Τιμή & Γραμμική Τάση", fontsize=9, fontweight="bold")
        ax1.legend(fontsize=8)
        ax1.grid(True, linestyle=":", alpha=0.5)
        _format_date_axis(ax1)

        ax2 = fig.add_subplot(222)
        ax2.plot(dates, res["step5"]["eps_t"], color="#8c564b", linewidth=1.1)
        ax2.axhline(0, color="black", linestyle="--", linewidth=0.7)
        ax2.set_title("Στοχαστικότητα ε(t)", fontsize=9, fontweight="bold")
        ax2.grid(True, linestyle=":", alpha=0.5)
        _format_date_axis(ax2)

        ax3 = fig.add_subplot(223)
        s11 = res["step11"]
        ax3.scatter(s11["log_n"], s11["log_rs"], color="#d62728", s=35)
        ax3.plot(s11["log_n"], s11["intercept"] + s11["H"] * s11["log_n"], color="#1f77b4")
        ax3.set_title(f"Εκθέτης Hurst H = {s11['H']:.3f}", fontsize=9, fontweight="bold")
        ax3.grid(True, linestyle=":", alpha=0.5)

        ax4 = fig.add_subplot(224)
        diff_pct = res["step6"]["diff_pct"]
        ax4.hist(diff_pct, bins=18, color="#6baed6", edgecolor="white")
        ax4.axvline(res["step10"]["var95_pct"], color="#d62728", linestyle="--", label=f"VaR 95%: {res['step10']['var95_pct']:.2f}%")
        ax4.set_title("Κατανομή Μεταβολών & VaR 95%", fontsize=9, fontweight="bold")
        ax4.legend(fontsize=8)
        ax4.grid(True, linestyle=":", alpha=0.5)

        fig.suptitle(f"Βήμα 18: Συνοπτική Επισκόπηση & Συμπεράσματα — {name}", fontsize=11, fontweight="bold")

    fig.tight_layout()