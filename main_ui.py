import os
import warnings
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from data_loader import get_available_datasets, load_market_file
from analysis_engine import run_full_analysis
from visualizer import plot_step

warnings.filterwarnings("ignore", category=FutureWarning)


STEPS_LABELS = [
    "1. Γραφική παράσταση χρονοσειράς",
    "2. Έλεγχος στασιμότητας αρχικής",
    "3. Υπολογισμός συνάρτησης τάσης m(t)",
    "4. Κυκλικότητα / Εποχικότητα s(t) (FFT)",
    "5. Χρονοσειρά στοχαστικότητας ε(t)",
    "6. Πρώτες διαφορές (∇P & DP%)",
    "7. Έλεγχος στασιμότητας πρώτων διαφορών",
    "8. Ποσοστιαία κατανομή συχνοτήτων",
    "9. Τυπική απόκλιση & Διάστ. Εμπιστοσύνης 5%",
    "10. Ιστορική Τιμή σε Κίνδυνο (VaR)",
    "11. Εκτίμηση δείκτη Hurst & Μακρ. Μνήμη",
    "12. Συντελεστής αυτοσυσχέτισης r_k",
    "13. Διάγραμμα ε(n+1) ως προς ε(n)",
    "14. Φασικό πορτραίτο (ε(t), ∇P(t))",
    "15. Κινητοί Μ.Ο. SMA(20) & SMA(50)",
    "16. Πρώτες διαφορές SMA(20) & Στασιμότητα",
    "17. Εκτίμηση αστάθειας (Bollinger & ATR)",
    "18. Διατύπωση Συμπερασμάτων",
]


def format_step_details(step_num: int, res: dict) -> str:
    """Δημιουργεί αναλυτικό κείμενο με πίνακες και τιμές για το κάτω πλαίσιο του UI."""
    name = res["dataset_name"]

    if step_num == 1:
        s1 = res["step1"]
        return (
            f"ΒΗΜΑ 1: ΒΑΣΙΚΑ ΣΤΑΤΙΣΤΙΚΑ ΑΡΧΙΚΗΣ ΧΡΟΝΟΣΕΙΡΑΣ ({name})\n"
            f"• Πλήθος Παρατηρήσεων (N): {s1['N']} εβδομάδες\n"
            f"• Αρχική Τιμή: {s1['start_val']:,.2f}   |   Τελική Τιμή: {s1['end_val']:,.2f}   "
            f"|   Συνολική Μεταβολή: {s1['total_return_pct']:+.2f}%\n"
            f"• Μέσος Όρος (μ): {s1['mean']:,.2f}   |   Τυπική Απόκλιση (σ): {s1['std']:,.2f}\n"
            f"• Ελάχιστη Τιμή (Min): {s1['min']:,.2f}   |   Μέγιστη Τιμή (Max): {s1['max']:,.2f}"
        )

    elif step_num == 2:
        s2 = res["step2"]
        adf = s2["adf"]
        lines = [
            f"ΒΗΜΑ 2: ΕΛΕΓΧΟΣ ΣΤΑΣΙΜΟΤΗΤΑΣ ΑΡΧΙΚΗΣ ΧΡΟΝΟΣΕΙΡΑΣ ({name}) — Παρ. 3.4 Σημειώσεων",
            f"{'Διάστημα':<28} {'Μέσος Όρος (μ)':>16} {'Τυπ. Απόκλιση (σ)':>18} {'Αυτοσυσχ. r_1':>15}",
            "-" * 80,
        ]
        for it in s2["intervals"]:
            lines.append(f"{it['interval']:<28} {it['mean']:>16,.2f} {it['std']:>18,.2f} {it['r1']:>15.4f}")
        verdict = "ΣΤΑΣΙΜΗ (p < 0.05)" if adf["is_stationary"] else "ΜΗ ΣΤΑΣΙΜΗ (p >= 0.05)"
        lines.append("-" * 80)
        lines.append(
            f"Στατιστικός Έλεγχος ADF: ADF Stat = {adf['adf_stat']:.4f}, p-value = {adf['p_value']:.4f}  -->  Συμπέρασμα: {verdict}"
        )
        return "\n".join(lines)

    elif step_num == 3:
        s3 = res["step3"]
        direction = "Ανοδική (b > 0)" if s3["b"] > 0 else "Καθοδική (b < 0)"
        return (
            f"ΒΗΜΑ 3: ΥΠΟΛΟΓΙΣΜΟΣ ΣΥΝΑΡΤΗΣΗΣ ΤΑΣΗΣ m(t) = a + b·t (Ελάχιστα Τετράγωνα, Παρ. 3.3α)\n"
            f"• Εξίσωση Ευθείας Τάσης:  m(t) = {s3['a']:,.4f} + ({s3['b']:+.4f}) · t\n"
            f"• Κατεύθυνση Τάσης: {direction} (μεταβολή {s3['b']:+.4f} μονάδες ανά εβδομάδα)\n"
            f"• Συντελεστής Προσδιορισμού R² = {s3['r_squared']:.4f}   |   p-value κλίσης = {s3['p_value']:.4e}"
        )

    elif step_num == 4:
        s4 = res["step4"]
        lines = [
            f"ΒΗΜΑ 4: ΚΥΚΛΙΚΟΤΗΤΑ / ΕΠΟΧΙΚΟΤΗΤΑ s(t) ΜΕΣΩ ΑΝΑΛΥΣΗΣ FOURIER (FFT, Παρ. 3.3β)",
            f"{'Κατάταξη':<10} {'Συχνότητα f (1/εβδ)':>20} {'Περίοδος T (εβδ.)':>20} {'Περίοδος (Έτη)':>16} {'Πλάτος':>14}",
            "-" * 84,
        ]
        for idx, c in enumerate(s4["dominant"], 1):
            lines.append(
                f"#{idx:<9} {c['freq']:>20.5f} {c['period_weeks']:>20.2f} {c['period_years']:>16.2f} {c['amplitude']:>14,.2f}"
            )
        return "\n".join(lines)

    elif step_num == 5:
        s5 = res["step5"]
        return (
            f"ΒΗΜΑ 5: ΧΡΟΝΟΣΕΙΡΑ ΣΤΟΧΑΣΤΙΚΟΤΗΤΑΣ ε(t) = P(t) - m(t) - s(t) (Παρ. 3.3γ)\n"
            f"• Αποτυπώνει τις τυχαίες διακυμάνσεις / εξωγενή γεγονότα μετά την αφαίρεση τάσης & κυκλικότητας.\n"
            f"• Μέσος Όρος ε(t): {s5['mean']:.6f} (θεωρητικά 0)   |   Τυπική Απόκλιση (σ): {s5['std']:,.2f}\n"
            f"• Ελάχιστο ε(t): {s5['min']:,.2f}   |   Μέγιστο ε(t): {s5['max']:,.2f}"
        )

    elif step_num == 6:
        s6 = res["step6"]
        return (
            f"ΒΗΜΑ 6: ΠΡΩΤΕΣ ΔΙΑΦΟΡΕΣ ΑΡΧΙΚΗΣ ΧΡΟΝΟΣΕΙΡΑΣ (Παρ. 3.6, εξ. 3.5 & 3.6)\n"
            f"• Απόλυτες Πρώτες Διαφορές ∇P(t) = P(t+1) - P(t):  Μέσος = {s6['mean_abs']:+.2f},  Τυπ. Απόκλιση = {s6['std_abs']:,.2f}\n"
            f"• Ποσοστιαίες Μεταβολές DP(t) = [P(t+1)/P(t) - 1]:  Μέσος = {s6['mean_pct']:+.3f}%,  Τυπ. Απόκλιση = {s6['std_pct']:.3f}%"
        )

    elif step_num == 7:
        s7 = res["step7"]
        adf_a = s7["adf_abs"]
        adf_p = s7["adf_pct"]
        lines = [
            f"ΒΗΜΑ 7: ΕΛΕΓΧΟΣ ΣΤΑΣΙΜΟΤΗΤΑΣ ΤΩΝ ΠΡΩΤΩΝ ΔΙΑΦΟΡΩΝ ({name})",
            f"{'Διάστημα ∇P(t)':<28} {'Μέσος Όρος (μ)':>16} {'Τυπ. Απόκλιση (σ)':>18} {'Αυτοσυσχ. r_1':>15}",
            "-" * 80,
        ]
        for it in s7["intervals_abs"]:
            lines.append(f"{it['interval']:<28} {it['mean']:>16,.2f} {it['std']:>18,.2f} {it['r1']:>15.4f}")
        verdict = "ΣΤΑΣΙΜΗ (p < 0.05)" if adf_a["is_stationary"] else "ΜΗ ΣΤΑΣΙΜΗ"
        lines.append("-" * 80)
        lines.append(
            f"ADF Απόλυτων Διαφορών: Stat = {adf_a['adf_stat']:.4f}, p = {adf_a['p_value']:.2e} ({verdict})  |  "
            f"ADF Ποσοστιαίων: Stat = {adf_p['adf_stat']:.4f}, p = {adf_p['p_value']:.2e}"
        )
        return "\n".join(lines)

    elif step_num == 8:
        s8 = res["step8"]
        kurt_interp = "Λεπτόκυρτη («παχιές ουρές» - Lévy)" if s8["kurtosis_pct"] > 0.5 else "Κοντά στην Κανονική (Gauss)"
        return (
            f"ΒΗΜΑ 8: ΠΟΣΟΣΤΙΑΙΑ ΚΑΤΑΝΟΜΗ ΣΥΧΝΟΤΗΤΩΝ ΠΡΩΤΩΝ ΔΙΑΦΟΡΩΝ (Παρ. 1.2 & 3.6)\n"
            f"• Απόλυτες Διαφορές ∇P(t):  Ασυμμετρία (Skewness) = {s8['skew_abs']:+.3f}   |   Κύρτωση (Excess Kurtosis) = {s8['kurtosis_abs']:.3f}\n"
            f"• Ποσοστιαίες Μεταβολές DP(%):  Ασυμμετρία (Skewness) = {s8['skew_pct']:+.3f}   |   Κύρτωση (Excess Kurtosis) = {s8['kurtosis_pct']:.3f}\n"
            f"• Χαρακτηρισμός Κατανομής: {kurt_interp}"
        )

    elif step_num == 9:
        s9 = res["step9"]
        return (
            f"ΒΗΜΑ 9: ΤΥΠΙΚΗ ΑΠΟΚΛΙΣΗ & ΔΙΑΣΤΗΜΑ ΕΜΠΙΣΤΟΣΥΝΗΣ ΓΙΑ α = 5% (95% CI)\n"
            f"• Απόλυτες Διαφορές ∇P(t):  σ = {s9['sigma_abs']:,.2f}\n"
            f"   - Διάστημα Εμπιστοσύνης 95% κατανομής (μ ± 1.96·σ): [{s9['ci_dist_abs'][0]:,.2f}, {s9['ci_dist_abs'][1]:,.2f}]\n"
            f"   - Διάστημα Εμπιστοσύνης 95% μέσου όρου (μ ± 1.96·σ/√N): [{s9['ci_mean_abs'][0]:,.2f}, {s9['ci_mean_abs'][1]:,.2f}]\n"
            f"• Ποσοστιαίες Μεταβολές DP(%):  σ = {s9['sigma_pct']:.3f}%\n"
            f"   - Διάστημα Εμπιστοσύνης 95% κατανομής: [{s9['ci_dist_pct'][0]:.2f}%, {s9['ci_dist_pct'][1]:.2f}%]"
        )

    elif step_num == 10:
        s10 = res["step10"]
        return (
            f"ΒΗΜΑ 10: ΙΣΤΟΡΙΚΗ ΤΙΜΗ ΣΕ ΚΙΝΔΥΝΟ (VALUE AT RISK - VaR, Παρ. 4.14)\n"
            f"• VaR 95% (Επίπεδο σημαντικότητας α = 5% — 1 εβδομάδα):  {s10['var95_abs']:,.2f} μονάδες  ({s10['var95_pct']:.2f}%)\n"
            f"   -> Ερμηνεία: Με πιθανότητα 95%, η εβδομαδιαία ζημία δεν θα ξεπεράσει τις {abs(s10['var95_abs']):,.2f} μονάδες ({abs(s10['var95_pct']):.2f}%).\n"
            f"• VaR 99% (Επίπεδο σημαντικότητας α = 1% — ακραία ουρά): {s10['var99_abs']:,.2f} μονάδες  ({s10['var99_pct']:.2f}%)"
        )

    elif step_num == 11:
        s11 = res["step11"]
        lines = [
            f"ΒΗΜΑ 11: ΕΚΘΕΤΗΣ HURST (H) & ΜΑΚΡΟΠΡΟΘΕΣΜΗ ΜΝΗΜΗ (Μέθοδος R/S, Παρ. 4.2 - 4.4)",
            f"• Εκτιμώμενος Εκθέτης Hurst:  H = {s11['H']:.4f}   (R² γραμμικής παλινδρόμησης = {s11['r_squared']:.4f})",
            f"• Διάγνωση: {s11['regime']}",
            f"• Σύνδεση με EMH: {s11['emh_note']}",
            "  Πίνακας R/S: " + " | ".join([f"n={r['n']}: R/S={r['rs_mean']:.2f}" for r in s11["table"]]),
        ]
        return "\n".join(lines)

    elif step_num == 12:
        s12 = res["step12"]
        return (
            f"ΒΗΜΑ 12: ΣΥΝΤΕΛΕΣΤΗΣ ΑΥΤΟΣΥΣΧΕΤΙΣΗΣ r_k (Παρ. 3.5, εξ. 3.4)\n"
            f"• Αρχική Χρονοσειρά P(t):  r_1 = {s12['acf_P'][1]:.4f},  r_2 = {s12['acf_P'][2]:.4f},  r_5 = {s12['acf_P'][5]:.4f}\n"
            f"• Στοχαστικότητα ε(t):     r_1 = {s12['acf_eps'][1]:.4f},  r_2 = {s12['acf_eps'][2]:.4f},  r_5 = {s12['acf_eps'][5]:.4f}\n"
            f"• Όρια στατιστικής σημαντικότητας 95% (λευκός θόρυβος): ±{s12['conf_bound']:.4f}"
        )

    elif step_num == 13:
        s13 = res["step13"]
        return (
            f"ΒΗΜΑ 13: ΔΙΑΓΡΑΜΜΑ ΕΠΙΣΤΡΟΦΗΣ ε(n+1) ΩΣ ΠΡΟΣ ε(n)\n"
            f"• Συσχέτιση διαδοχικών τιμών στοχαστικότητας r(ε_n, ε_{{n+1}}) = {s13['corr_lag1']:.4f}\n"
            f"• Αν τα σημεία σχηματίζουν κυκλικό/ισοτροπικό νέφος γύρω από το (0,0), επικρατεί τυχαιότητα· "
            f"αν εμφανίζουν κλίση ή δομή, υπάρχει εναπομείνασα δυναμική εξάρτηση."
        )

    elif step_num == 14:
        s14 = res["step14"]
        return (
            f"ΒΗΜΑ 14: ΦΑΣΙΚΟ ΠΟΡΤΡΑΙΤΟ ΣΤΟΧΑΣΤΙΚΟΤΗΤΑΣ ε(t) ΜΕ ΠΡΩΤΕΣ ΔΙΑΦΟΡΕΣ ∇P(t) (Παρ. 3.7β)\n"
            f"• Απεικονίζει την τροχιά του συστήματος στον δισδιάστατο χώρο φάσεων (θέση ε(t), ταχύτητα μεταβολής ∇P(t)).\n"
            f"• Συντελεστής γραμμικής συσχέτισης (ε(t), ∇P(t)): r = {s14['corr_phase']:.4f}"
        )

    elif step_num == 15:
        s15 = res["step15"]
        last_p = res["P"][-1]
        last_20 = s15["sma20"][-1]
        last_50 = s15["sma50"][-1]
        signal = "Ανοδική (Golden Cross: SMA20 > SMA50)" if last_20 > last_50 else "Καθοδική (Death Cross: SMA20 < SMA50)"
        return (
            f"ΒΗΜΑ 15: ΚΙΝΗΤΟΙ ΜΕΣΟΙ ΟΡΟΙ SMA(20) & SMA(50) (Παρ. 4.12)\n"
            f"• Τρέχουσα Τιμή: {last_p:,.2f}   |   SMA(20) = {last_20:,.2f}   |   SMA(50) = {last_50:,.2f}\n"
            f"• Τεχνικό Σήμα Τάσης: {signal}"
        )

    elif step_num == 16:
        s16 = res["step16"]
        adf = s16["adf"]
        verdict = "ΣΤΑΣΙΜΗ (p < 0.05)" if adf["is_stationary"] else "ΜΗ ΣΤΑΣΙΜΗ (p >= 0.05)"
        return (
            f"ΒΗΜΑ 16: ΠΡΩΤΕΣ ΔΙΑΦΟΡΕΣ ΤΟΥ SMA(20) & ΕΛΕΓΧΟΣ ΣΤΑΣΙΜΟΤΗΤΑΣ\n"
            f"• Στατιστικός Έλεγχος ADF: ADF Stat = {adf['adf_stat']:.4f},  p-value = {adf['p_value']:.4f}\n"
            f"• Συμπέρασμα Στασιμότητας ∇SMA(20): {verdict}"
        )

    elif step_num == 17:
        s17 = res["step17"]
        atr_str = (
            f"Τελευταίος ATR(14) = {s17['atr14'][-1]:,.2f} ({s17['atr_pct'][-1]:.2f}% της τιμής)"
            if s17["has_ohlc"] and s17["atr14"] is not None
            else "Μη διαθέσιμα High/Low"
        )
        return (
            f"ΒΗΜΑ 17: ΕΚΤΙΜΗΣΗ ΑΣΤΑΘΕΙΑΣ ΣΥΜΠΕΡΙΦΟΡΑΣ ΧΡΟΝΟΣΕΙΡΑΣ (Παρ. 4.8 & 4.13)\n"
            f"• Μεταβλητότητα Αποδόσεων 1ου Μισού: σ_1 = {s17['vol_first_half']:.2f}%   |   "
            f"2ου Μισού: σ_2 = {s17['vol_second_half']:.2f}%   (Έλεγχος Levene p = {s17['levene_p']:.4f})\n"
            f"• Δείκτης Average True Range: {atr_str}"
        )

    elif step_num == 18:
        return res["step18"]

    return ""


class EconophysicsApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Υπολογιστικά Οικονομικά — Ανάλυση Χρηματιστηριακών Χρονοσειρών | Δημιουργός: Κωνσταντίνος Μουρουσιάδης (ΔΠΘ)")
        self.geometry("1320x840")
        self.minsize(1100, 720)

        self.datasets = get_available_datasets("data")
        self.current_results = None
        self.current_step = 1

        self._build_ui()

        if self.datasets:
            first_key = list(self.datasets.keys())[0]
            self.dataset_combo.set(first_key)
            self._load_and_analyze(self.datasets[first_key], first_key)

    def _build_ui(self):
        # --- Πάνω Μπάρα Εργαλείων ---
        top_bar = ttk.Frame(self, padding=(10, 8))
        top_bar.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top_bar, text="Επιλογή Δείκτη:", font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT, padx=(0, 6))

        self.dataset_combo = ttk.Combobox(
            top_bar,
            values=list(self.datasets.keys()),
            state="readonly",
            width=36,
            font=("Segoe UI", 10),
        )
        self.dataset_combo.pack(side=tk.LEFT, padx=(0, 10))
        self.dataset_combo.bind("<<ComboboxSelected>>", self._on_dataset_selected)

        ttk.Button(top_bar, text="Άνοιγμα Αρχείου (.xlsx / .csv)...", command=self._open_custom_file).pack(side=tk.LEFT, padx=4)
        ttk.Button(top_bar, text="Εξαγωγή Όλων των Διαγραμμάτων (PNG)", command=self._export_all_charts).pack(side=tk.LEFT, padx=4)
        ttk.Button(top_bar, text="Αντιγραφή Κειμένου Βήματος", command=self._copy_text).pack(side=tk.LEFT, padx=4)

        self.status_label = ttk.Label(top_bar, text="", foreground="#1f77b4", font=("Segoe UI", 9, "bold"))
        self.status_label.pack(side=tk.RIGHT, padx=6)

        # --- Κάτω Μπάρα Υπογραφής Δημιουργού ---
        footer_bar = ttk.Frame(self, padding=(10, 4))
        footer_bar.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Separator(self, orient=tk.HORIZONTAL).pack(side=tk.BOTTOM, fill=tk.X)

        ttk.Label(
            footer_bar,
            text="Δημιουργός: Κωνσταντίνος Μουρουσιάδης — Δημοκρίτειο Πανεπιστήμιο Θράκης (ΔΠΘ)",
            foreground="#444444",
            font=("Segoe UI", 9, "italic"),
        ).pack(side=tk.RIGHT)

        # --- Κύριο Σώμα ---
        main_paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 6))

        left_frame = ttk.LabelFrame(main_paned, text="Βήματα Εργασίας (1 - 18)", padding=6)
        main_paned.add(left_frame, weight=0)

        self.steps_listbox = tk.Listbox(
            left_frame,
            width=36,
            height=22,
            font=("Segoe UI", 10),
            activestyle="none",
            selectbackground="#1f77b4",
            selectforeground="white",
            exportselection=False,
        )
        for lbl in STEPS_LABELS:
            self.steps_listbox.insert(tk.END, lbl)
        self.steps_listbox.pack(fill=tk.BOTH, expand=True)
        self.steps_listbox.selection_set(0)
        self.steps_listbox.bind("<<ListboxSelect>>", self._on_step_selected)

        right_frame = ttk.Frame(main_paned)
        main_paned.add(right_frame, weight=1)

        chart_frame = ttk.Frame(right_frame)
        chart_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(8.5, 4.8), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_frame)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        toolbar = NavigationToolbar2Tk(self.canvas, chart_frame)
        toolbar.update()

        text_frame = ttk.LabelFrame(right_frame, text="Αριθμητικά Αποτελέσματα & Ερμηνεία", padding=6)
        text_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=(6, 0))

        self.output_text = tk.Text(text_frame, height=11, wrap=tk.WORD, font=("Consolas", 10))
        scrollbar = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.output_text.yview)
        self.output_text.configure(yscrollcommand=scrollbar.set)
        self.output_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    def _load_and_analyze(self, filepath: str, display_name: str):
        try:
            loaded = load_market_file(filepath)
            info = loaded["info"]
            self.current_results = run_full_analysis(loaded["df"], display_name)
            self.status_label.config(
                text=f"N = {info['n_points']} | {info['start_date']} - {info['end_date']}"
            )
            self._refresh_view()
        except Exception as exc:
            messagebox.showerror("Σφάλμα Φόρτωσης", f"Αδυναμία επεξεργασίας αρχείου:\n{exc}")

    def _on_dataset_selected(self, event=None):
        key = self.dataset_combo.get()
        if key in self.datasets:
            self._load_and_analyze(self.datasets[key], key)

    def _open_custom_file(self):
        filepath = filedialog.askopenfilename(
            title="Επιλογή Αρχείου Δεδομένων",
            filetypes=[("Excel & CSV Files", "*.xlsx *.xls *.csv"), ("All Files", "*.*")],
        )
        if not filepath:
            return
        name = os.path.splitext(os.path.basename(filepath))[0]
        self.datasets[name] = filepath
        self.dataset_combo["values"] = list(self.datasets.keys())
        self.dataset_combo.set(name)
        self._load_and_analyze(filepath, name)

    def _on_step_selected(self, event=None):
        sel = self.steps_listbox.curselection()
        if not sel:
            return
        self.current_step = sel[0] + 1
        self._refresh_view()

    def _refresh_view(self):
        if not self.current_results:
            return
        plot_step(self.fig, self.current_step, self.current_results)
        self.canvas.draw()

        details = format_step_details(self.current_step, self.current_results)
        self.output_text.delete("1.0", tk.END)
        self.output_text.insert(tk.END, details)

    def _copy_text(self):
        content = self.output_text.get("1.0", tk.END).strip()
        if content:
            self.clipboard_clear()
            self.clipboard_append(content)
            messagebox.showinfo("Αντιγραφή", "Το κείμενο αντιγράφηκε στο πρόχειρο (Clipboard)!")

    def _export_all_charts(self):
        if not self.current_results:
            return
        safe_name = "".join(c if c.isalnum() or c in " _-" else "_" for c in self.current_results["dataset_name"]).strip()
        out_dir = os.path.join("charts_output", safe_name)
        os.makedirs(out_dir, exist_ok=True)

        export_fig = Figure(figsize=(10, 5.8), dpi=220)
        for step in range(1, 19):
            plot_step(export_fig, step, self.current_results)
            fname = f"Step_{step:02d}.png"
            export_fig.savefig(os.path.join(out_dir, fname), bbox_inches="tight")

        with open(os.path.join(out_dir, "Step_18_Symperasmata.txt"), "w", encoding="utf-8") as f:
            f.write(self.current_results["step18"])

        messagebox.showinfo(
            "Ολοκλήρωση Εξαγωγής",
            f"Αποθηκεύτηκαν επιτυχώς και τα 18 διαγράμματα + τα συμπεράσματα στον φάκελο:\n{os.path.abspath(out_dir)}",
        )


if __name__ == "__main__":
    app = EconophysicsApp()
    app.mainloop()