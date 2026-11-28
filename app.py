import numpy as np
import plotly.graph_objects as go
import streamlit as st

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="Adaptive Optical Link & Receiver Optimization Suite",
    page_icon="📡",
    layout="wide",
)

# Physical Constants (SI Units)
H_PLANCK = 6.62607015e-34  # J.s
C_LIGHT = 2.99792458e8     # m/s
E_CHARGE = 1.60217663e-19  # C
K_BOLTZ = 1.380649e-23     # J/K

# Q-factor lookup for common Target BERs: BER = 0.5 * erfc(Q / sqrt(2))
BER_Q_MAP = {
    "1e-6 (Q = 4.75)": 4.753,
    "1e-9 (Q = 6.00) [Standard]": 5.998,
    "1e-12 (Q = 7.03) [High-Speed]": 7.034,
}

# =============================================================================
# PHYSICS ENGINE (Units 4, 5, 6 & 7 — J.M. Senior)
# =============================================================================
def calc_responsivity(eta: float, wavelength_nm: float) -> float:
    """Responsivity R = (eta * e * lambda) / (h * c) [A/W]"""
    lam_m = wavelength_nm * 1e-9
    return (eta * E_CHARGE * lam_m) / (H_PLANCK * C_LIGHT)


def calc_noise_variances(
    p_avg_w: float,
    R: float,
    B_hz: float,
    I_d_a: float,
    M: float,
    x_excess: float,
    T_k: float,
    R_L_ohm: float,
    F_n_db: float,
):
    """Returns mean-square noise currents (A^2) for Thermal, Dark, and Shot noise."""
    F_n_lin = 10 ** (F_n_db / 10.0)
    var_thermal = (4.0 * K_BOLTZ * T_k * B_hz * F_n_lin) / R_L_ohm
    F_M = M ** x_excess
    I_p = R * p_avg_w
    var_dark = 2.0 * E_CHARGE * I_d_a * B_hz * (M ** 2) * F_M
    var_shot = 2.0 * E_CHARGE * I_p * B_hz * (M ** 2) * F_M
    return var_thermal, var_dark, var_shot


def calc_q_factor(
    p_avg_w: float,
    R: float,
    B_hz: float,
    I_d_a: float,
    M: float,
    x_excess: float,
    T_k: float,
    R_L_ohm: float,
    F_n_db: float,
) -> float:
    """Gaussian approximation Q-factor for OOK (I_1 = 2*M*R*P_avg, I_0 = 0)."""
    F_n_lin = 10 ** (F_n_db / 10.0)
    var_thermal = (4.0 * K_BOLTZ * T_k * B_hz * F_n_lin) / R_L_ohm
    F_M = M ** x_excess

    # Bit '1' peak power = 2 * P_avg (assuming ideal extinction ratio)
    I_1 = 2.0 * M * R * p_avg_w
    var_1 = 2.0 * E_CHARGE * (2.0 * R * p_avg_w + I_d_a) * B_hz * (M ** 2) * F_M + var_thermal
    var_0 = 2.0 * E_CHARGE * I_d_a * B_hz * (M ** 2) * F_M + var_thermal

    return I_1 / (np.sqrt(var_1) + np.sqrt(var_0))


def calc_receiver_sensitivity_dbm(
    Q_target: float,
    R: float,
    B_hz: float,
    I_d_a: float,
    M: float,
    x_excess: float,
    T_k: float,
    R_L_ohm: float,
    F_n_db: float,
) -> float:
    """Solves for minimum average optical power (dBm) required to achieve Q_target."""
    low_dbm, high_dbm = -80.0, 20.0
    for _ in range(55):
        mid_dbm = 0.5 * (low_dbm + high_dbm)
        p_w = 10 ** ((mid_dbm - 30.0) / 10.0)
        q_val = calc_q_factor(p_w, R, B_hz, I_d_a, M, x_excess, T_k, R_L_ohm, F_n_db)
        if q_val >= Q_target:
            high_dbm = mid_dbm
        else:
            low_dbm = mid_dbm
    return high_dbm


def find_optimum_apd_gain(
    Q_target: float,
    R: float,
    B_hz: float,
    I_d_a: float,
    x_excess: float,
    T_k: float,
    R_L_ohm: float,
    F_n_db: float,
    m_max: int = 120,
):
    """Sweeps APD gain M from 1 to m_max to find M_opt that minimizes sensitivity."""
    m_vals = np.linspace(1, m_max, 120)
    sens_vals = np.array(
        [
            calc_receiver_sensitivity_dbm(Q_target, R, B_hz, I_d_a, m, x_excess, T_k, R_L_ohm, F_n_db)
            for m in m_vals
        ]
    )
    best_idx = int(np.argmin(sens_vals))
    return m_vals, sens_vals, float(m_vals[best_idx]), float(sens_vals[best_idx])


def calc_rise_time_ns(
    L_km: float,
    t_tx_ns: float,
    t_rx_ns: float,
    D_ps_nm_km: float,
    delta_lambda_nm: float,
    fiber_type: str,
    modal_bw_mhz_km: float,
):
    """Computes chromatic, modal, and total system rise times (in ns)."""
    # Chromatic dispersion rise time (ps -> ns)
    t_chrom_ns = abs(D_ps_nm_km) * delta_lambda_nm * L_km * 1e-3

    # Modal dispersion rise time (only for Multimode Fiber)
    if fiber_type == "Multimode Fiber (MMF)" and modal_bw_mhz_km > 0:
        # t_mod (ns) = 440 * L_km / B_0 (MHz.km)
        t_mod_ns = (440.0 * L_km) / modal_bw_mhz_km
    else:
        t_mod_ns = 0.0

    t_sys_ns = 1.1 * np.sqrt(t_tx_ns**2 + t_rx_ns**2 + t_chrom_ns**2 + t_mod_ns**2)
    return t_chrom_ns, t_mod_ns, t_sys_ns


# =============================================================================
# SIDEBAR CONTROLS
# =============================================================================
st.sidebar.title("⚙️ System Parameters")

# 1. Transmitter Settings
with st.sidebar.expander("1. Transmitter (Unit 4)", expanded=True):
    source_type = st.selectbox("Optical Source", ["DFB Laser", "LED"])
    wavelength_nm = st.selectbox("Wavelength (nm)", [1550, 1310, 850], index=0)
    mod_format = st.radio("Modulation Format", ["NRZ", "RZ"], horizontal=True)
    bit_rate_gbps = st.slider("Bit Rate (Gbps)", 0.1, 20.0, 2.5, step=0.1)

    default_ptx = 0.0 if source_type == "DFB Laser" else -12.0
    default_sw = 0.1 if source_type == "DFB Laser" else 40.0
    default_ttx = 0.15 if source_type == "DFB Laser" else 2.0

    tx_power_dbm = st.number_input("Launch Power (dBm)", value=default_ptx, step=0.5)
    spectral_width_nm = st.number_input("Spectral Width Δλ (nm)", value=default_sw, min_value=0.01, step=0.1)
    t_tx_ns = st.number_input("Tx Rise Time (ns)", value=default_ttx, min_value=0.01, step=0.05)

# 2. Fiber Channel Settings
with st.sidebar.expander("2. Fiber Channel (Unit 7)", expanded=True):
    fiber_type = st.selectbox("Fiber Type", ["Single-Mode Fiber (SMF)", "Multimode Fiber (MMF)"])
    fiber_length_km = st.slider("Link Distance (km)", 1.0, 150.0, 50.0, step=1.0)

    # Sensible defaults based on wavelength
    if wavelength_nm == 1550:
        default_att, default_disp = 0.20, 17.0
    elif wavelength_nm == 1310:
        default_att, default_disp = 0.35, 1.0
    else:
        default_att, default_disp = 2.50, 85.0

    attenuation_db_km = st.number_input("Attenuation α (dB/km)", value=default_att, min_value=0.05, step=0.05)
    dispersion_d = st.number_input("Chromatic Dispersion D (ps/nm·km)", value=default_disp, step=0.5)

    modal_bw = 0.0
    if fiber_type == "Multimode Fiber (MMF)":
        modal_bw = st.number_input("Modal Bandwidth-Distance (MHz·km)", value=500.0, min_value=50.0, step=50.0)

    c1, c2 = st.columns(2)
    num_splices = c1.number_input("Splices", value=5, min_value=0, step=1)
    splice_loss_db = c2.number_input("Loss/Splice (dB)", value=0.1, min_value=0.0, step=0.05)

    c3, c4 = st.columns(2)
    num_connectors = c3.number_input("Connectors", value=2, min_value=0, step=1)
    conn_loss_db = c4.number_input("Loss/Conn (dB)", value=0.5, min_value=0.0, step=0.1)

    safety_margin_db = st.number_input("System Safety Margin (dB)", value=6.0, min_value=0.0, step=0.5)

# 3. Receiver Settings
with st.sidebar.expander("3. Receiver & Noise (Units 5 & 6)", expanded=True):
    detector_type = st.radio("Photodetector Type", ["APD", "PIN"], horizontal=True)
    ber_label = st.selectbox("Target BER", list(BER_Q_MAP.keys()), index=1)
    Q_target = BER_Q_MAP[ber_label]

    eta = st.slider("Quantum Efficiency (η)", 0.30, 0.95, 0.80, step=0.05)
    dark_current_na = st.number_input("Dark Current I_d (nA)", value=10.0, min_value=0.1, step=1.0)
    load_res_ohm = st.number_input("Load Resistance R_L (Ω)", value=1000.0, min_value=50.0, step=100.0)
    temp_k = st.number_input("Temperature T (K)", value=300.0, min_value=200.0, max_value=400.0, step=5.0)
    amp_nf_db = st.number_input("Amplifier Noise Figure F_n (dB)", value=3.0, min_value=0.0, step=0.5)
    t_rx_ns = st.number_input("Rx Rise Time (ns)", value=0.15, min_value=0.01, step=0.05)

    if detector_type == "APD":
        default_x = 0.35 if wavelength_nm == 850 else 0.70
        x_excess = st.slider("APD Excess Noise Index (x)", 0.25, 1.00, default_x, step=0.05)
        auto_opt_m = st.checkbox("Auto-use Optimum Gain (M_opt)", value=True)
        manual_m = st.slider("Manual APD Gain (M)", 2, 120, 20, disabled=auto_opt_m)
    else:
        x_excess = 0.0
        auto_opt_m = False
        manual_m = 1.0

# =============================================================================
# CORE CALCULATIONS
# =============================================================================
bit_rate_hz = bit_rate_gbps * 1e9
# Receiver electrical noise bandwidth B (Hz)
rx_bw_hz = 0.7 * bit_rate_hz if mod_format == "NRZ" else 1.0 * bit_rate_hz
R_resp = calc_responsivity(eta, wavelength_nm)
I_d_amps = dark_current_na * 1e-9

# APD Optimization Sweep
m_sweep, sens_sweep, m_opt, sens_opt_dbm = find_optimum_apd_gain(
    Q_target, R_resp, rx_bw_hz, I_d_amps, x_excess if detector_type == "APD" else 0.7, temp_k, load_res_ohm, amp_nf_db
)

if detector_type == "APD":
    M_used = m_opt if auto_opt_m else float(manual_m)
    rx_sens_dbm = calc_receiver_sensitivity_dbm(
        Q_target, R_resp, rx_bw_hz, I_d_amps, M_used, x_excess, temp_k, load_res_ohm, amp_nf_db
    )
else:
    M_used = 1.0
    rx_sens_dbm = calc_receiver_sensitivity_dbm(
        Q_target, R_resp, rx_bw_hz, I_d_amps, 1.0, 0.0, temp_k, load_res_ohm, amp_nf_db
    )

# Power Budget
fiber_loss_db = fiber_length_km * attenuation_db_km
total_splice_db = num_splices * splice_loss_db
total_conn_db = num_connectors * conn_loss_db
total_loss_db = fiber_loss_db + total_splice_db + total_conn_db + safety_margin_db
rx_power_dbm = tx_power_dbm - (fiber_loss_db + total_splice_db + total_conn_db)
power_margin_db = (tx_power_dbm - rx_sens_dbm) - total_loss_db
power_pass = power_margin_db >= 0

# Rise-Time Budget
t_chrom_ns, t_mod_ns, t_sys_ns = calc_rise_time_ns(
    fiber_length_km, t_tx_ns, t_rx_ns, dispersion_d, spectral_width_nm, fiber_type, modal_bw
)
t_max_ns = (0.7 / bit_rate_gbps) if mod_format == "NRZ" else (0.35 / bit_rate_gbps)
rise_pass = t_sys_ns <= t_max_ns

# Actual SNR at Received Power
p_rx_w = 10 ** ((rx_power_dbm - 30.0) / 10.0)
var_th, var_dk, var_sh = calc_noise_variances(
    p_rx_w, R_resp, rx_bw_hz, I_d_amps, M_used, x_excess, temp_k, load_res_ohm, amp_nf_db
)
sig_power_a2 = (M_used * R_resp * p_rx_w) ** 2
snr_actual_db = 10.0 * np.log10(sig_power_a2 / (var_th + var_dk + var_sh))

# =============================================================================
# HEADER & TOP VERDICT BANNER
# =============================================================================
st.title("📡 Adaptive Optical Fiber Link Feasibility & Receiver Optimization Suite")
st.caption(
    f"Active Configuration: **{source_type}** @ **{wavelength_nm} nm** | **{fiber_type}** ({fiber_length_km:.0f} km) | "
    f"**{bit_rate_gbps:.1f} Gbps {mod_format}** | **{detector_type} Receiver** (R = {R_resp:.3f} A/W)"
)

if power_pass and rise_pass:
    st.success(
        f"✅ **LINK FEASIBLE** — Both Power Budget (+{power_margin_db:.2f} dB margin) and "
        f"Rise-Time Budget ({t_sys_ns:.3f} ns ≤ {t_max_ns:.3f} ns) are satisfied."
    )
elif not power_pass and rise_pass:
    st.error(
        f"❌ **LINK FAILED — ATTENUATION LIMITED** — Power deficit of {abs(power_margin_db):.2f} dB. "
        f"Check the Adaptive Recommendations tab for hardware upgrades."
    )
elif power_pass and not rise_pass:
    st.error(
        f"❌ **LINK FAILED — DISPERSION LIMITED** — System rise time ({t_sys_ns:.3f} ns) exceeds "
        f"the {mod_format} limit ({t_max_ns:.3f} ns). Check Adaptive Recommendations."
    )
else:
    st.error(
        f"❌ **LINK FAILED — BOTH ATTENUATION & DISPERSION LIMITED** — Power deficit of {abs(power_margin_db):.2f} dB "
        f"and Rise Time exceeds limit ({t_sys_ns:.3f} ns > {t_max_ns:.3f} ns)."
    )

# 4 KPI Metric Cards
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric(
    "Power Margin",
    f"{power_margin_db:+.2f} dB",
    delta="Pass" if power_pass else "Fail",
    delta_color="normal" if power_pass else "inverse",
)
kpi2.metric(
    "System Rise Time",
    f"{t_sys_ns:.3f} ns",
    delta=f"Limit: {t_max_ns:.3f} ns",
    delta_color="normal" if rise_pass else "inverse",
)
kpi3.metric(
    "Physics-Derived Sensitivity",
    f"{rx_sens_dbm:.2f} dBm",
    delta=f"Rx Power: {rx_power_dbm:.2f} dBm",
    delta_color="off",
)
kpi4.metric(
    "Optimum APD Gain (M_opt)" if detector_type == "APD" else "Detector Gain (M)",
    f"M = {M_used:.1f}" if detector_type == "APD" else "M = 1 (PIN)",
    delta=f"SNR: {snr_actual_db:.1f} dB",
    delta_color="off",
)

st.divider()

# =============================================================================
# 4 INTERACTIVE TABS
# =============================================================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 1. Power & Rise-Time Budgets",
        "🔬 2. Receiver Noise & APD Optimization",
        "📈 3. Reach vs. Bit-Rate Curve",
        "💡 4. Adaptive Recommendations",
    ]
)

# -----------------------------------------------------------------------------
# TAB 1: POWER & RISE-TIME BUDGETS
# -----------------------------------------------------------------------------
with tab1:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Optical Link Power Budget")
        loss_labels = ["Fiber Attenuation", "Splice Losses", "Connector Losses", "Safety Margin"]
        loss_values = [fiber_loss_db, total_splice_db, total_conn_db, safety_margin_db]

        fig_pwr = go.Figure(
            data=[
                go.Bar(
                    x=loss_labels,
                    y=loss_values,
                    text=[f"{v:.2f} dB" for v in loss_values],
                    textposition="auto",
                    marker_color=["#2563EB", "#3B82F6", "#60A5FA", "#F59E0B"],
                )
            ]
        )
        fig_pwr.update_layout(
            yaxis_title="Loss (dB)",
            height=360,
            margin=dict(t=20, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_pwr, use_container_width=True)

        st.markdown(
            f"""
            - **Available Power Budget ($P_{{tx}} - P_{{sens}}$):** `{tx_power_dbm - rx_sens_dbm:.2f} dB`
            - **Total System Losses + Safety Margin:** `{total_loss_db:.2f} dB`
            - **Net Power Margin:** `{power_margin_db:+.2f} dB`
            """
        )

    with col2:
        st.subheader("System Rise-Time Budget")
        rt_labels = ["Tx Rise", "Rx Rise", "Chromatic Disp.", "Modal Disp.", "Total System", f"Max ({mod_format})"]
        rt_values = [t_tx_ns, t_rx_ns, t_chrom_ns, t_mod_ns, t_sys_ns, t_max_ns]
        rt_colors = [
            "#6366F1",
            "#818CF8",
            "#EC4899",
            "#F43F5E",
            "#10B981" if rise_pass else "#EF4444",
            "#64748B",
        ]

        fig_rt = go.Figure(
            data=[
                go.Bar(
                    x=rt_labels,
                    y=rt_values,
                    text=[f"{v:.3f} ns" for v in rt_values],
                    textposition="auto",
                    marker_color=rt_colors,
                )
            ]
        )
        fig_rt.update_layout(
            yaxis_title="Rise Time (ns)",
            height=360,
            margin=dict(t=20, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_rt, use_container_width=True)

        st.markdown(
            f"""
            - **Formula:** $t_{{sys}} = 1.1\\sqrt{{t_{{tx}}^2 + t_{{rx}}^2 + t_{{chrom}}^2 + t_{{mod}}^2}}$
            - **Calculated System Rise Time:** `{t_sys_ns:.3f} ns`
            - **Maximum Allowed ({mod_format}):** `{t_max_ns:.3f} ns`
            """
        )

# -----------------------------------------------------------------------------
# TAB 2: RECEIVER NOISE & APD OPTIMIZATION
# -----------------------------------------------------------------------------
with tab2:
    colA, colB = st.columns([3, 2])

    with colA:
        st.subheader("Receiver Sensitivity vs. APD Multiplication Gain (M)")
        fig_apd = go.Figure()
        fig_apd.add_trace(
            go.Scatter(
                x=m_sweep,
                y=sens_sweep,
                mode="lines",
                name="Sensitivity Curve",
                line=dict(color="#2563EB", width=3),
            )
        )
        fig_apd.add_trace(
            go.Scatter(
                x=[m_opt],
                y=[sens_opt_dbm],
                mode="markers+text",
                name=f"Optimum Gain (M_opt = {m_opt:.1f})",
                marker=dict(color="#10B981", size=12, symbol="star"),
                text=[f"M_opt = {m_opt:.1f} ({sens_opt_dbm:.2f} dBm)"],
                textposition="top right",
            )
        )
        if detector_type == "APD" and not auto_opt_m:
            fig_apd.add_trace(
                go.Scatter(
                    x=[M_used],
                    y=[rx_sens_dbm],
                    mode="markers",
                    name=f"Selected M = {M_used:.1f}",
                    marker=dict(color="#EF4444", size=10),
                )
            )
        fig_apd.update_layout(
            xaxis_title="APD Multiplication Factor (M)",
            yaxis_title="Required Receiver Sensitivity (dBm) — Lower is Better",
            height=380,
            margin=dict(t=20, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_apd, use_container_width=True)
        st.info(
            "**Physics Insight:** Below $M_{opt}$, receiver **thermal noise** dominates. "
            "Above $M_{opt}$, **excess avalanche shot noise** ($M^{2+x}$) grows faster than signal power ($M^2$), degrading sensitivity."
        )

    with colB:
        st.subheader("Receiver Noise Variance Breakdown")
        total_var = var_th + var_dk + var_sh
        noise_pct = [100 * var_th / total_var, 100 * var_sh / total_var, 100 * var_dk / total_var]
        noise_labels = ["Thermal Noise", "Quantum (Shot) Noise", "Dark Current Noise"]

        fig_noise = go.Figure(
            data=[
                go.Pie(
                    labels=noise_labels,
                    values=noise_pct,
                    hole=0.45,
                    marker_colors=["#F59E0B", "#3B82F6", "#8B5CF6"],
                )
            ]
        )
        fig_noise.update_layout(height=320, margin=dict(t=20, b=20, l=20, r=20))
        st.plotly_chart(fig_noise, use_container_width=True)

        st.markdown(
            f"""
            - **Thermal Noise ($\overline{{i_t^2}}$):** `{var_th:.2e} A²`
            - **Shot Noise ($\overline{{i_q^2}}$):** `{var_sh:.2e} A²`
            - **Dark Noise ($\overline{{i_d^2}}$):** `{var_dk:.2e} A²`
            """
        )

# -----------------------------------------------------------------------------
# TAB 3: REACH VS. BIT-RATE CURVE
# -----------------------------------------------------------------------------
with tab3:
    st.subheader("Attenuation-Limited vs. Dispersion-Limited Transmission Reach")
    br_grid_gbps = np.geomspace(0.1, 25.0, 50)
    reach_att = []
    reach_disp = []

    fixed_losses = total_splice_db + total_conn_db + safety_margin_db
    for br in br_grid_gbps:
        bw_hz = (0.7 if mod_format == "NRZ" else 1.0) * br * 1e9
        if detector_type == "APD":
            _, _, _, sens_br = find_optimum_apd_gain(
                Q_target, R_resp, bw_hz, I_d_amps, x_excess, temp_k, load_res_ohm, amp_nf_db, m_max=80
            )
        else:
            sens_br = calc_receiver_sensitivity_dbm(
                Q_target, R_resp, bw_hz, I_d_amps, 1.0, 0.0, temp_k, load_res_ohm, amp_nf_db
            )

        # Max attenuation-limited distance
        l_att = max(0.0, (tx_power_dbm - sens_br - fixed_losses) / attenuation_db_km)
        reach_att.append(l_att)

        # Max dispersion-limited distance
        t_lim = (0.7 / br) if mod_format == "NRZ" else (0.35 / br)
        rem_sq = (t_lim / 1.1) ** 2 - t_tx_ns**2 - t_rx_ns**2
        if rem_sq <= 0:
            reach_disp.append(0.0)
        else:
            t_fib_max = np.sqrt(rem_sq)
            c_chrom = abs(dispersion_d) * spectral_width_nm * 1e-3
            c_mod = (440.0 / modal_bw) if (fiber_type == "Multimode Fiber (MMF)" and modal_bw > 0) else 0.0
            denom = np.sqrt(c_chrom**2 + c_mod**2)
            l_disp = (t_fib_max / denom) if denom > 1e-9 else 300.0
            reach_disp.append(min(l_disp, 300.0))

    fig_reach = go.Figure()
    fig_reach.add_trace(
        go.Scatter(
            x=br_grid_gbps,
            y=reach_att,
            mode="lines",
            name="Attenuation Limit",
            line=dict(color="#2563EB", width=3),
        )
    )
    fig_reach.add_trace(
        go.Scatter(
            x=br_grid_gbps,
            y=reach_disp,
            mode="lines",
            name="Dispersion Limit",
            line=dict(color="#EC4899", width=3, dash="dash"),
        )
    )
    fig_reach.add_trace(
        go.Scatter(
            x=[bit_rate_gbps],
            y=[fiber_length_km],
            mode="markers+text",
            name="Current Link Design",
            marker=dict(color="#10B981" if (power_pass and rise_pass) else "#EF4444", size=14),
            text=["Current Link"],
            textposition="top right",
        )
    )
    fig_reach.update_layout(
        xaxis_title="Bit Rate (Gbps) [Log Scale]",
        yaxis_title="Max Transmission Distance (km)",
        xaxis_type="log",
        yaxis_range=[0, max(160, fiber_length_km * 1.2)],
        height=430,
        margin=dict(t=20, b=20, l=20, r=20),
    )
    st.plotly_chart(fig_reach, use_container_width=True)
    st.caption("Your link is feasible only if the **Current Link** dot lies **below both** the Attenuation Limit and Dispersion Limit curves.")

# -----------------------------------------------------------------------------
# TAB 4: ADAPTIVE RECOMMENDATIONS
# -----------------------------------------------------------------------------
with tab4:
    st.subheader("Adaptive Hardware Configuration Comparison")
    st.write(
        f"Evaluating all standard Transmitter–Receiver combinations for your target link: "
        f"**{fiber_length_km:.0f} km** at **{bit_rate_gbps:.1f} Gbps ({mod_format})**, **{wavelength_nm} nm**."
    )

    configs = [
        ("LED", -12.0, 40.0, 2.0, "PIN"),
        ("LED", -12.0, 40.0, 2.0, "APD"),
        ("DFB Laser", 0.0, 0.1, 0.15, "PIN"),
        ("DFB Laser", 0.0, 0.1, 0.15, "APD"),
    ]

    rows = []
    for src, ptx, sw, ttx, det in configs:
        if det == "APD":
            _, _, m_c, sens_c = find_optimum_apd_gain(
                Q_target, R_resp, rx_bw_hz, I_d_amps, 0.35 if wavelength_nm == 850 else 0.70, temp_k, load_res_ohm, amp_nf_db
            )
            gain_str = f"M_opt = {m_c:.1f}"
        else:
            sens_c = calc_receiver_sensitivity_dbm(
                Q_target, R_resp, rx_bw_hz, I_d_amps, 1.0, 0.0, temp_k, load_res_ohm, amp_nf_db
            )
            gain_str = "M = 1"

        pm = (ptx - sens_c) - total_loss_db
        _, _, ts = calc_rise_time_ns(fiber_length_km, ttx, t_rx_ns, dispersion_d, sw, fiber_type, modal_bw)
        ok_p, ok_r = pm >= 0, ts <= t_max_ns

        if ok_p and ok_r:
            verdict = "✅ Feasible"
        elif not ok_p and ok_r:
            verdict = "❌ Attenuation Limited"
        elif ok_p and not ok_r:
            verdict = "❌ Dispersion Limited"
        else:
            verdict = "❌ Both Failed"

        rows.append(
            {
                "Source": src,
                "Detector": det,
                "Gain": gain_str,
                "Sensitivity (dBm)": f"{sens_c:.2f}",
                "Power Margin (dB)": f"{pm:+.2f}",
                "System Rise Time (ns)": f"{ts:.3f}",
                "Status": verdict,
            }
        )

    st.table(rows)

    if not (power_pass and rise_pass):
        st.markdown("### Recommended Fixes for Current Link:")
        if not power_pass:
            if source_type == "LED":
                st.write("- **Upgrade Source to DFB Laser:** Increases launch power (~+12 dB gain) and dramatically cuts spectral width.")
            if detector_type == "PIN":
                st.write("- **Upgrade Detector to APD:** Internal avalanche gain improves receiver sensitivity by ~8–12 dB.")
            if wavelength_nm == 850:
                st.write("- **Shift to 1310 nm or 1550 nm:** Drops fiber attenuation from ~2.5 dB/km down to 0.20–0.35 dB/km.")
        if not rise_pass:
            if fiber_type == "Multimode Fiber (MMF)":
                st.write("- **Switch to Single-Mode Fiber (SMF):** Eliminates intermodal dispersion completely.")
            if source_type == "LED":
                st.write("- **Switch to DFB Laser:** Cuts spectral width $\\Delta\\lambda$ from ~40 nm to ~0.1 nm, slashing chromatic dispersion.")
            if mod_format == "RZ":
                st.write("- **Switch from RZ to NRZ:** Doubles the maximum allowable rise time ($0.7/B_T$ vs $0.35/B_T$).")
            if wavelength_nm == 1550:
                st.write("- **Operate at 1310 nm (Zero-Dispersion Window)** or add a Dispersion Compensating Fiber (DCF).")