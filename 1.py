"""
Titrage successif d'un mélange (Acide Fort HCl + Acide Faible AcOH) par la soude (NaOH).
Version INTERACTIVE avec interface Tkinter :
- Plusieurs paramètres pertinents réglables via curseurs (sliders) :
    n(HCl), n(AH), Va, Cb, pKa de l'acide faible
- Les 3 courbes (pH seul, sigma_corr seul, superposition) se mettent à jour
  SIMULTANÉMENT en temps réel dès qu'un curseur est modifié.
- Exécution directe sous Spyder (F5).
"""

import numpy as np
import tkinter as tk
from tkinter import ttk
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.ticker import MultipleLocator

Ke = 1.0e-14

# Conductivités molaires ioniques en S.cm².mol⁻¹ (fixes)
lam_H = 349.8
lam_OH = 198.3
lam_Na = 50.1
lam_Cl = 76.3
lam_ac = 40.9

V_MAX_ML = 30.0
N_POINTS = 400


def simuler_titrage_successif(n_fort, n_faible, V_a_mL, C_b, pKa):
    Ka = 10.0 ** (-pKa)
    V_a = V_a_mL * 1e-3

    V_b_vals = np.linspace(0.0, V_MAX_ML, N_POINTS)
    pH_vals = np.zeros(len(V_b_vals))
    sigma_corr_vals = np.zeros(len(V_b_vals))

    for i, V_b_mL in enumerate(V_b_vals):
        V_b = V_b_mL * 1e-3
        V_tot = V_a + V_b

        C_Na = (C_b * V_b) / V_tot
        C_fort = n_fort / V_tot
        C_faible = n_faible / V_tot

        def f_pH(pH):
            H = 10.0 ** (-pH)
            OH = Ke / H
            A_minus = C_faible * (Ka / (H + Ka))
            return C_Na + H - OH - C_fort - A_minus

        p_low, p_high = 0.0, 14.0
        for _ in range(40):
            p_mid = (p_low + p_high) / 2.0
            if f_pH(p_mid) > 0:
                p_low = p_mid
            else:
                p_high = p_mid

        pH_sol = (p_low + p_high) / 2.0
        pH_vals[i] = pH_sol

        H_eq = 10.0 ** (-pH_sol)
        OH_eq = Ke / H_eq
        alpha = Ka / (H_eq + Ka)
        A_eq = C_faible * alpha

        sigma_brute = (lam_H * H_eq + lam_OH * OH_eq + lam_Na * C_Na + lam_Cl * C_fort + lam_ac * A_eq) / 10.0
        sigma_corr_vals[i] = sigma_brute * (V_tot / V_a)

    return V_b_vals, pH_vals, sigma_corr_vals


class TitrageApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Titrage successif interactif — HCl + AcOH par NaOH |  Script préparé par le Professeur : Zakaria AIT EL CAID |  Professor | Researcher |  Casablanca, Morocco | +212 6 79 89 54 14")
        self.root.geometry("1250x780")

        # ------------------- Panneau de contrôle (gauche) -------------------
        panel = ttk.Frame(root, padding=12)
        panel.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Label(panel, text="Paramètres du titrage", font=("Segoe UI", 13, "bold")).pack(pady=(0, 12))

        # Définition des paramètres réglables : (nom, min, max, valeur init, résolution, unité)
        self.params_def = [
            ("n_fort",   0.0001, 0.0010, 0.0003, 0.00001, "mol",  "n(HCl) — acide fort"),
            ("n_faible", 0.0001, 0.0010, 0.0004, 0.00001, "mol",  "n(AH) — acide faible"),
            ("V_a_mL",   5.0,    50.0,   20.0,   0.5,     "mL",   "Va — volume initial"),
            ("C_b",      0.01,   0.20,   0.05,   0.005,   "mol/L","Cb — conc. NaOH"),
            ("pKa",      3.0,    6.0,    4.76,   0.05,    "",     "pKa de l'acide faible"),
        ]

        self.vars = {}
        self.value_labels = {}

        for key, vmin, vmax, vinit, res, unit, label_txt in self.params_def:
            frame = ttk.Frame(panel)
            frame.pack(fill=tk.X, pady=8)

            top = ttk.Frame(frame)
            top.pack(fill=tk.X)
            ttk.Label(top, text=label_txt, font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)
            lbl_val = ttk.Label(top, text=f"{vinit:g} {unit}", font=("Segoe UI", 10))
            lbl_val.pack(side=tk.RIGHT)
            self.value_labels[key] = (lbl_val, unit)

            var = tk.DoubleVar(value=vinit)
            self.vars[key] = var

            scale = ttk.Scale(
                frame, from_=vmin, to=vmax, orient=tk.HORIZONTAL,
                variable=var, command=lambda val, k=key: self.on_change(k)
            )
            scale.pack(fill=tk.X)

        ttk.Separator(panel, orient="horizontal").pack(fill=tk.X, pady=14)

        self.info_var = tk.StringVar(value="")
        ttk.Label(panel, textvariable=self.info_var, font=("Segoe UI", 10),
                  foreground="#333333", justify=tk.LEFT, wraplength=250).pack(fill=tk.X)

        ttk.Button(panel, text="Réinitialiser", command=self.reset_params).pack(pady=16, fill=tk.X)

        # ------------------- Zone graphique (droite) -------------------
        fig = plt.Figure(figsize=(9.5, 7.5), dpi=100)
        self.fig = fig
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15])
        self.ax_ph = fig.add_subplot(gs[0, 0])
        self.ax_sigma = fig.add_subplot(gs[0, 1])
        self.ax_combo = fig.add_subplot(gs[1, :])
        self.ax_combo_sigma = self.ax_combo.twinx()

        self.canvas = FigureCanvasTkAgg(fig, master=root)
        self.canvas.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.update_plot()

    def on_change(self, key):
        lbl, unit = self.value_labels[key]
        val = self.vars[key].get()
        if key in ("n_fort", "n_faible"):
            lbl.config(text=f"{val:.5f} {unit}")
        elif key == "pKa":
            lbl.config(text=f"{val:.2f}")
        else:
            lbl.config(text=f"{val:.3f} {unit}")
        self.update_plot()

    def reset_params(self):
        for key, vmin, vmax, vinit, res, unit, label_txt in self.params_def:
            self.vars[key].set(vinit)
            self.on_change(key)

    def update_plot(self):
        n_fort = self.vars["n_fort"].get()
        n_faible = self.vars["n_faible"].get()
        V_a_mL = self.vars["V_a_mL"].get()
        C_b = self.vars["C_b"].get()
        pKa = self.vars["pKa"].get()

        V_b, pH, sigma_corr = simuler_titrage_successif(n_fort, n_faible, V_a_mL, C_b, pKa)

        Veq1 = (n_fort / C_b) * 1000
        Veq2 = ((n_fort + n_faible) / C_b) * 1000

        # -------- pH seul --------
        ax = self.ax_ph
        ax.clear()
        ax.plot(V_b, pH, color="#1f77b4", lw=2.0)
        ax.set_title("pH = f(Vb)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Vb (mL)", fontsize=9)
        ax.set_ylabel("pH", fontsize=9)
        ax.set_xlim(0, V_MAX_ML)
        ax.set_ylim(0, 14)
        ax.xaxis.set_minor_locator(MultipleLocator(2.0))
        ax.grid(alpha=0.4)
        self._tracer_eq(ax, Veq1, Veq2, 1.0)

        # -------- sigma seul --------
        ax = self.ax_sigma
        ax.clear()
        ax.plot(V_b, sigma_corr, color="#2ca02c", lw=2.0)
        ax.set_title("sigma_corr = f(Vb)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Vb (mL)", fontsize=9)
        ax.set_ylabel("sigma_corr (mS/cm)", fontsize=9)
        ax.set_xlim(0, V_MAX_ML)
        ax.xaxis.set_minor_locator(MultipleLocator(2.0))
        ax.grid(alpha=0.4)
        y0 = sigma_corr.min() + 0.05 * (sigma_corr.max() - sigma_corr.min() + 1e-9)
        self._tracer_eq(ax, Veq1, Veq2, y0)

        # -------- superposition --------
        self.ax_combo.clear()
        self.ax_combo_sigma.clear()
        ax1 = self.ax_combo
        ax2 = self.ax_combo_sigma
        ax1.plot(V_b, pH, color="#1f77b4", lw=2.2, label="pH")
        ax1.set_xlabel("Volume de NaOH versé Vb (mL)", fontsize=9, fontweight="bold")
        ax1.set_ylabel("pH", fontsize=9, fontweight="bold", color="#1f77b4")
        ax1.tick_params(axis='y', labelcolor="#1f77b4")
        ax1.set_xlim(0, V_MAX_ML)
        ax1.set_ylim(0, 14)
        ax1.xaxis.set_minor_locator(MultipleLocator(2.0))
        ax1.grid(alpha=0.4)

        ax2.plot(V_b, sigma_corr, color="#2ca02c", lw=2.2, linestyle="--", label="sigma_corr")
        ax2.set_ylabel("sigma_corr (mS/cm)", fontsize=9, fontweight="bold", color="#2ca02c")
        ax2.tick_params(axis='y', labelcolor="#2ca02c")

        self._tracer_eq(ax1, Veq1, Veq2, 1.0)
        l1, la1 = ax1.get_legend_handles_labels()
        l2, la2 = ax2.get_legend_handles_labels()
        ax1.legend(l1 + l2, la1 + la2, loc="lower right", fontsize=8, frameon=True)
        ax1.set_title("Superposition pH & sigma_corr", fontsize=10, fontweight="bold")

        self.fig.tight_layout()
        self.canvas.draw_idle()

        self.info_var.set(
            f"Veq1 = {Veq1:.2f} mL   (dosage HCl)\n"
            f"Veq2 = {Veq2:.2f} mL   (dosage HCl + AH)\n"
            f"ΔVeq = {Veq2 - Veq1:.2f} mL"
        )

    @staticmethod
    def _tracer_eq(ax, Veq1, Veq2, y_text):
        if 0 <= Veq1 <= V_MAX_ML:
            ax.axvline(Veq1, color="#d62728", linestyle=":", lw=1.6)
            ax.text(Veq1, y_text, f" Veq1={Veq1:.1f}", color="#d62728", fontsize=8, rotation=90)
        if 0 <= Veq2 <= V_MAX_ML:
            ax.axvline(Veq2, color="#9467bd", linestyle=":", lw=1.6)
            ax.text(Veq2, y_text, f" Veq2={Veq2:.1f}", color="#9467bd", fontsize=8, rotation=90)


def main():
    root = tk.Tk()
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    app = TitrageApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
