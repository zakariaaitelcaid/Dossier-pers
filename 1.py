import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# Configuration de la page Streamlit
st.set_page_config(page_title="TP Virtuel CPGE - Titrage Acido-Basique", layout="wide")

# Bandeau institutionnel supérieur
st.markdown("""
    <div style="background-color: #1a365d; padding: 15px; border-radius: 8px; margin-bottom: 20px;">
        <h2 style="color: white; margin: 0; font-size: 20px;">🌟 SCRIPT PRÉPARÉ PAR LE PROFESSEUR : ZAKARIA AIT EL CAID 🌟</h2>
        <p style="color: #90cdf4; margin: 5px 0 0 0; font-size: 14px; font-style: italic;">
            Professor  | Researcher in Materials Science | Casablanca, Morocco | +212 6 79 89 54 14
        </p>
    </div>
""", unsafe_allow_html=True)

st.title("🧪 Simulateur de Titrage Acido-Basique (pH-métrie & Conductimétrie)")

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


# ------------------- Panneau de contrôle (Sidebar) -------------------
st.sidebar.header("Paramètres du titrage")

n_fort = st.sidebar.slider("n(HCl) — acide fort (mol)", 0.0001, 0.0010, 0.0003, 0.00001, format="%.5f")
n_faible = st.sidebar.slider("n(AH) — acide faible (mol)", 0.0001, 0.0010, 0.0004, 0.00001, format="%.5f")
V_a_mL = st.sidebar.slider("Va — volume initial (mL)", 5.0, 50.0, 20.0, 0.5)
C_b = st.sidebar.slider("Cb — conc. NaOH (mol/L)", 0.01, 0.20, 0.05, 0.005)
pKa = st.sidebar.slider("pKa de l'acide faible", 3.0, 6.0, 4.76, 0.05)

# Calculs
V_b, pH, sigma_corr = simuler_titrage_successif(n_fort, n_faible, V_a_mL, C_b, pKa)

Veq1 = (n_fort / C_b) * 1000
Veq2 = ((n_fort + n_faible) / C_b) * 1000

# Affichage des volumes d'équivalence dans la barre latérale
st.sidebar.markdown("---")
st.sidebar.subheader("Résultats clés")
st.sidebar.markdown(f"**Veq1** = {Veq1:.2f} mL (dosage HCl)")
st.sidebar.markdown(f"**Veq2** = {Veq2:.2f} mL (dosage HCl + AH)")
st.sidebar.markdown(f"**ΔVeq** = {Veq2 - Veq1:.2f} mL")


# Fonction pour tracer les lignes d'équivalence
def tracer_eq(ax, Veq1, Veq2, y_text):
    if 0 <= Veq1 <= V_MAX_ML:
        ax.axvline(Veq1, color="#d62728", linestyle=":", lw=1.6)
        ax.text(Veq1, y_text, f" Veq1={Veq1:.1f}", color="#d62728", fontsize=8, rotation=90)
    if 0 <= Veq2 <= V_MAX_ML:
        ax.axvline(Veq2, color="#9467bd", linestyle=":", lw=1.6)
        ax.text(Veq2, y_text, f" Veq2={Veq2:.1f}", color="#9467bd", fontsize=8, rotation=90)


# ------------------- Zone graphique -------------------
fig = plt.Figure(figsize=(10, 8), dpi=100)
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15])
ax_ph = fig.add_subplot(gs[0, 0])
ax_sigma = fig.add_subplot(gs[0, 1])
ax_combo = fig.add_subplot(gs[1, :])
ax_combo_sigma = ax_combo.twinx()

# -------- pH seul --------
ax_ph.plot(V_b, pH, color="#1f77b4", lw=2.0)
ax_ph.set_title("pH = f(Vb)", fontsize=10, fontweight="bold")
ax_ph.set_xlabel("Vb (mL)", fontsize=9)
ax_ph.set_ylabel("pH", fontsize=9)
ax_ph.set_xlim(0, V_MAX_ML)
ax_ph.set_ylim(0, 14)
ax_ph.xaxis.set_minor_locator(MultipleLocator(2.0))
ax_ph.grid(alpha=0.4)
tracer_eq(ax_ph, Veq1, Veq2, 1.0)

# -------- sigma seul --------
ax_sigma.plot(V_b, sigma_corr, color="#2ca02c", lw=2.0)
ax_sigma.set_title("sigma_corr = f(Vb)", fontsize=10, fontweight="bold")
ax_sigma.set_xlabel("Vb (mL)", fontsize=9)
ax_sigma.set_ylabel("sigma_corr (mS/cm)", fontsize=9)
ax_sigma.set_xlim(0, V_MAX_ML)
ax_sigma.xaxis.set_minor_locator(MultipleLocator(2.0))
ax_sigma.grid(alpha=0.4)
y0 = sigma_corr.min() + 0.05 * (sigma_corr.max() - sigma_corr.min() + 1e-9)
tracer_eq(ax_sigma, Veq1, Veq2, y0)

# -------- superposition --------
ax_combo.plot(V_b, pH, color="#1f77b4", lw=2.2, label="pH")
ax_combo.set_xlabel("Volume de NaOH versé Vb (mL)", fontsize=9, fontweight="bold")
ax_combo.set_ylabel("pH", fontsize=9, fontweight="bold", color="#1f77b4")
ax_combo.tick_params(axis='y', labelcolor="#1f77b4")
ax_combo.set_xlim(0, V_MAX_ML)
ax_combo.set_ylim(0, 14)
ax_combo.xaxis.set_minor_locator(MultipleLocator(2.0))
ax_combo.grid(alpha=0.4)

ax_combo_sigma.plot(V_b, sigma_corr, color="#2ca02c", lw=2.2, linestyle="--", label="sigma_corr")
ax_combo_sigma.set_ylabel("sigma_corr (mS/cm)", fontsize=9, fontweight="bold", color="#2ca02c")
ax_combo_sigma.tick_params(axis='y', labelcolor="#2ca02c")

tracer_eq(ax_combo, Veq1, Veq2, 1.0)
l1, la1 = ax_combo.get_legend_handles_labels()
l2, la2 = ax_combo_sigma.get_legend_handles_labels()
ax_combo.legend(l1 + l2, la1 + la2, loc="lower right", fontsize=8, frameon=True)
ax_combo.set_title("Superposition pH & sigma_corr", fontsize=10, fontweight="bold")

fig.tight_layout()

# Affichage dans Streamlit
st.pyplot(fig)