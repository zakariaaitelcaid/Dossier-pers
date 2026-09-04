import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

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

st.title("🧪 Simulateur de Titrage Acido-Basique (pH-métrie & Conductimétrie Avancé)")

# ==========================================
# 1. BASE DE DONNÉES ÉTENDUE DES ACIDES
# ==========================================
BIBLIOTHEQUE_ACIDES = {
    "Acide Chlorhydrique (Fort)": [-2.0],
    "Acide Nitrique (Fort)": [-1.5],
    "Acide Acétique (pKa = 4.76)": [4.76],
    "Acide Formique (pKa = 3.75)": [3.75],
    "Acide Benzoïque (pKa = 4.20)": [4.20],
    "Acide Propanoïque (pKa = 4.87)": [4.87],
    "Acide Hypochloreux (pKa = 7.53)": [7.53],
    "Acide Oxalique (pKa = 1.25, 4.14)": [1.25, 4.14],
    "Acide Tartrique (pKa = 2.98, 4.34)": [2.98, 4.34],
    "Acide Carbonique (pKa = 6.35, 10.33)": [6.35, 10.33],
    "Acide Phosphorique (pKa = 2.15, 7.20, 12.35)": [2.15, 7.20, 12.35],
    "Acide Citrique (pKa = 3.13, 4.76, 6.40)": [3.13, 4.76, 6.40],
}

# ==========================================
# 2. MOTEUR DE SIMULATION BIAXIAL
# ==========================================
def simuler_titrage_complet(pKa_list, C_a, V_a_mL, C_b):
    pKa_list = np.sort(np.atleast_1d(pKa_list))
    n = len(pKa_list)
    Ka = 10.0 ** (-pKa_list)
    Ke = 1.0e-14

    V_a = V_a_mL * 1e-3
    n_a_tot = C_a * V_a
    V_b_vals = np.linspace(0, 30.0, 450)

    pH_vals = np.zeros(len(V_b_vals))
    sigma_corr_vals = np.zeros(len(V_b_vals))

    lam_H = 350.0
    lam_OH = 198.0
    lam_Na = 50.1
    lam_anion_base = 40.0

    for i, V_b_mL in enumerate(V_b_vals):
        V_b = V_b_mL * 1e-3
        V_tot = V_a + V_b

        C_0 = n_a_tot / V_tot
        C_Na = (C_b * V_b) / V_tot

        def f_pH(pH):
            H = 10.0 ** (-pH)
            OH = Ke / H
            denom = H ** n
            prod_Ka = 1.0
            for k in range(n):
                prod_Ka *= Ka[k]
                denom += prod_Ka * (H ** (n - 1 - k))

            somme_charges = 0.0
            prod_b = 1.0
            for j in range(1, n + 1):
                prod_b *= Ka[j - 1]
                somme_charges += j * prod_b * (H ** (n - j))

            A_charge = C_0 * (somme_charges / denom)
            return C_Na + H - OH - A_charge

        p_low, p_high = 0.0, 14.0
        for _ in range(60):
            p_mid = (p_low + p_high) / 2.0
            if f_pH(p_mid) > 0:
                p_low = p_mid
            else:
                p_high = p_mid

        pH_sol = (p_low + p_high) / 2.0
        pH_vals[i] = pH_sol

        H_eq = 10.0 ** (-pH_sol)
        OH_eq = Ke / H_eq

        denom = H_eq ** n
        prod_Ka = 1.0
        coeffs = [1.0]
        for k in range(n):
            prod_Ka *= Ka[k]
            coeffs.append(prod_Ka)
            denom += prod_Ka * (H_eq ** (n - 1 - k))

        alphas = [(coeffs[j] * (H_eq ** (n - j))) / denom for j in range(n + 1)]

        sigma_brute = lam_H * H_eq + lam_OH * OH_eq + lam_Na * C_Na
        for j in range(1, n + 1):
            sigma_brute += (j * lam_anion_base) * (C_0 * alphas[j])

        sigma_brute = sigma_brute / 10.0
        sigma_corr_vals[i] = sigma_brute * (V_tot / V_a)

    dpH_dV = np.gradient(pH_vals, V_b_vals)
    return V_b_vals, pH_vals, sigma_corr_vals, dpH_dV


def calculer_equivalences(pKa_list, C_a, V_a_mL, C_b, V_b_vals, pH_vals, dpH_dV):
    n = len(np.atleast_1d(pKa_list))
    pKa_sorted = np.sort(np.atleast_1d(pKa_list))
    resultats = []

    for j in range(1, n + 1):
        V_theo = j * C_a * V_a_mL / C_b
        if V_theo <= 0 or V_theo >= V_b_vals[-1]:
            continue

        fenetre = 1.0 + 0.15 * V_b_vals[-1]
        mask = (V_b_vals >= V_theo - fenetre) & (V_b_vals <= V_theo + fenetre)
        if not np.any(mask):
            continue

        idx_locaux = np.where(mask)[0]
        idx_max = idx_locaux[np.argmax(np.abs(dpH_dV[idx_locaux]))]

        Veq_detecte = V_b_vals[idx_max]
        pH_a_Veq = pH_vals[idx_max]

        V_demi = Veq_detecte / 2.0 if j == 1 else (Veq_detecte + resultats[-1][0]) / 2.0
        idx_demi = np.argmin(np.abs(V_b_vals - V_demi))
        pH_demi = pH_vals[idx_demi]

        pKa_correspondant = pKa_sorted[j - 1]
        resultats.append((Veq_detecte, pH_a_Veq, pH_demi, pKa_correspondant))

    return resultats


# ==========================================
# 3. INTERFACE STREAMLIT (SIDEBAR & INPUTS)[cite: 2]
# ==========================================
st.sidebar.header("Paramètres du titrage")

nom_acide_actuel = st.sidebar.selectbox("Choix de l'acide :", list(BIBLIOTHEQUE_ACIDES.keys()), index=2)
Ca = st.sidebar.slider("Concentration Ca (mol/L)", 0.001, 0.1, 0.01, 0.001, format="%.3f")
Va = st.sidebar.slider("Volume initial Va (mL)", 5.0, 30.0, 20.0, 1.0)
Cb = st.sidebar.slider("Concentration Cb (mol/L)", 0.005, 0.2, 0.05, 0.005, format="%.3f")

afficher_derivee = st.sidebar.checkbox("Afficher la dérivée dpH/dV (tangentes)", value=False)

# Récupération des pKa de l'acide choisi[cite: 2]
pKas = BIBLIOTHEQUE_ACIDES[nom_acide_actuel]

# Exécution de la simulation[cite: 2]
V_b_vals, pH_vals, sigma_vals, dpH_dV = simuler_titrage_complet(pKas, Ca, Va, Cb)
resultats = calculer_equivalences(pKas, Ca, Va, Cb, V_b_vals, pH_vals, dpH_dV)

# Affichage des résultats dans la barre latérale[cite: 2]
st.sidebar.markdown("---")
st.sidebar.subheader("Résultats calculés")
lignes_texte = []
for k, (Veq, pH_eq, pH_demi, pKa_val) in enumerate(resultats, start=1):
    lignes_texte.append(f"**Éq.{k}** : Veq = {Veq:.2f} mL | pKa ≈ {pH_demi:.2f}")
if not resultats:
    lignes_texte.append("Aucune équivalence dans [0-30 mL].")

for ligne in lignes_texte:
    st.sidebar.markdown(ligne)


# ==========================================
# 4. CONSTRUCTION DES GRAPHIQUES (MATPLOTLIB)[cite: 2]
# ==========================================
fig = Figure(figsize=(10, 8), dpi=100)
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.2], hspace=0.35, wspace=0.25, left=0.08, right=0.92, top=0.93, bottom=0.08)

ax_pH = fig.add_subplot(gs[0, 0])     # pH seul (haut-gauche)[cite: 2]
ax_sigma = fig.add_subplot(gs[0, 1])  # Conductivité seule (haut-droite)[cite: 2]
ax_comb = fig.add_subplot(gs[1, :])   # Superposition combinée (bas)[cite: 2]
ax_comb_sigma = ax_comb.twinx()       # Double axe pour le combiné[cite: 2]
ax_comb_deriv = ax_comb.twinx()       # Axe optionnel pour la dérivée[cite: 2]
ax_comb_deriv.spines["right"].set_position(("outward", 60))
ax_comb_deriv.set_visible(False)

# Fonction pour tracer les lignes d'équivalence verticales[cite: 2]
def tracer_lignes_eq(ax):
    for Veq, _, _, _ in resultats:
        if 0 <= Veq <= 30.0:
            ax.axvline(Veq, color="red", linestyle=":", lw=1.5)

# 1. Tracé pH seul[cite: 2]
ax_pH.plot(V_b_vals, pH_vals, color="#1f77b4", lw=2)
ax_pH.set_title("pH = f(Vb)", fontsize=10, fontweight="bold")
ax_pH.set_ylim(0, 14)
ax_pH.set_xlim(0, 30)
ax_pH.grid(True, alpha=0.3)
ax_pH.set_ylabel("pH")
tracer_lignes_eq(ax_pH)

# 2. Tracé Conductivité seule[cite: 2]
ax_sigma.plot(V_b_vals, sigma_vals, color="#2ca02c", lw=2)
ax_sigma.set_title(r"$\sigma_{corr} = f(Vb)$", fontsize=10, fontweight="bold")
ax_sigma.set_xlim(0, 30)
ax_sigma.grid(True, alpha=0.3)
ax_sigma.set_ylabel(r"$\sigma_{corr}$ (mS/cm)")
tracer_lignes_eq(ax_sigma)

# 3. Tracé combiné[cite: 2]
ax_comb.plot(V_b_vals, pH_vals, color="#1f77b4", lw=2.5, label="pH")
ax_comb_sigma.plot(V_b_vals, sigma_vals, color="#2ca02c", lw=2.5, linestyle="--", label=r"$\sigma_{corr}$")

if afficher_derivee:
    ax_comb_deriv.plot(V_b_vals, dpH_dV, color="#d62728", lw=1.5, linestyle=":", label="dpH/dV")
    ax_comb_deriv.set_visible(True)
    ax_comb_deriv.set_ylabel("dpH/dV", color="#d62728")
    ax_comb_deriv.tick_params(axis="y", labelcolor="#d62728")

ax_comb.set_title(f"Simulation : {nom_acide_actuel}", fontsize=11, fontweight="bold")
ax_comb.set_ylim(0, 14)
ax_comb.set_xlim(0, 30)
ax_comb.grid(True, alpha=0.3)
ax_comb.set_xlabel("Volume de NaOH versé Vb (mL)", fontweight="bold")
ax_comb.set_ylabel("pH", color="#1f77b4")
ax_comb_sigma.set_ylabel(r"$\sigma_{corr}$ (mS/cm)", color="#2ca02c")
tracer_lignes_eq(ax_comb)

# Gestion de la légende combinée[cite: 2]
lignes = [ax_comb.get_lines()[0], ax_comb_sigma.get_lines()[0]]
labels = ["pH", r"$\sigma_{corr}$"]
if afficher_derivee:
    lignes.append(ax_comb_deriv.get_lines()[0])
    labels.append("dpH/dV")
ax_comb.legend(lignes, labels, loc="lower right", framealpha=0.9)

# Affichage du graphique final dans Streamlit
st.pyplot(fig)