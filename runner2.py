# app.py
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

# --------------------------------------------------
# Page config
# --------------------------------------------------
st.set_page_config(
    page_title="WTP Demo – A-la-carte vs Subscription vs Hybrid",
    layout="wide",
)

# --------------------------------------------------
# Base data / assumptions
# --------------------------------------------------
SERVICES = ["Datasets", "Model API", "Notebooks"]

DEFAULT_SEGMENTS = pd.DataFrame({
    "segment": ["Enterprise B2B", "Mid-market B2B", "Individual"],
    "customers": [300, 700, 4000],
})

DEFAULT_WTP = pd.DataFrame({
    "segment": ["Enterprise B2B", "Mid-market B2B", "Individual"],
    "Datasets":  [1200, 600, 80],
    "Model API": [1500, 800, 120],
    "Notebooks":[ 600, 300, 50],
}).set_index("segment")

# --------------------------------------------------
# Helper functions
# --------------------------------------------------
def evolve_wtp(base_df: pd.DataFrame, uplift: float, t: int) -> pd.DataFrame:
    """
    Apply multiplicative discovery uplift for period t:
    WTP_t = WTP_0 * (1 + uplift)^t
    """
    out = base_df.copy()
    factor = (1 + uplift) ** t
    for s in SERVICES:
        out[s] = base_df[s] * factor
    return out


def intensity_multiplier(wtp: float, price: float, k: float, eps: float, cap: float = 3.0) -> float:
    """
    Usage intensity multiplier after adoption.
    If WTP >> price, customers use more; capped.
    """
    if price <= 0:
        return 1.0
    ratio = (wtp / price) - 1.0
    mult = 1.0 + k * max(0.0, ratio) ** eps
    return min(mult, cap)


def seats_multiplier(total_wtp: float, sub_price: float, sigma: float, cap: float = 5.0) -> float:
    """
    Extra seats per B2B customer under subscription/hybrid as value increases.
    """
    if sub_price <= 0:
        return 1.0
    ratio = (total_wtp / sub_price) - 1.0
    mult = 1.0 + sigma * max(0.0, ratio)
    return min(mult, cap)


def revenue_ala_carte(
    wtp_mat: pd.DataFrame,
    prices: dict,
    segments_df: pd.DataFrame,
    k: float,
    eps: float,
) -> float:
    """
    A-la-carte:
    - Buy each service if WTP_service >= price_service
    - One "unit" per customer, scaled by intensity multiplier
    """
    rev = 0.0
    for seg, row in wtp_mat.iterrows():
        n = int(segments_df.loc[segments_df["segment"] == seg, "customers"].item())
        for s in SERVICES:
            wtp = row[s]
            price = prices[s]
            if wtp >= price:
                mult = intensity_multiplier(wtp, price, k, eps)
                rev += price * mult * n
    return rev


def revenue_subscription(
    wtp_mat: pd.DataFrame,
    sub_prices: dict,
    segments_df: pd.DataFrame,
    sigma: float,
    k: float,
    eps: float,
) -> float:
    """
    Subscription:
    - Segment subscribes if sum(WTP) >= subscription price.
    - Seats expand with seats_multiplier; intensity adds extra usage per seat.
    """
    rev = 0.0
    for seg, row in wtp_mat.iterrows():
        n = int(segments_df.loc[segments_df["segment"] == seg, "customers"].item())
        total_wtp = row[SERVICES].sum()
        price = sub_prices[seg]
        if total_wtp >= price:
            seats_mult = seats_multiplier(total_wtp, price, sigma)
            use_mult = intensity_multiplier(total_wtp, price, k, eps)
            rev += price * seats_mult * use_mult * n
    return rev


def revenue_hybrid(
    wtp_mat: pd.DataFrame,
    sub_prices: dict,
    prem_price: dict,
    segments_df: pd.DataFrame,
    sigma: float,
    k: float,
    eps: float,
) -> float:
    """
    Hybrid:
    - Subscription for Datasets + Notebooks if WTP_D+WTP_N >= hybrid sub price.
    - Model API remains premium a-la-carte.
    - Seats + intensity apply to the subscription part; intensity to premium as well.
    """
    rev = 0.0
    for seg, row in wtp_mat.iterrows():
        n = int(segments_df.loc[segments_df["segment"] == seg, "customers"].item())

        # Sub for Datasets + Notebooks
        sub_wtp = row["Datasets"] + row["Notebooks"]
        sub_price = sub_prices[seg]
        if sub_wtp >= sub_price:
            seats_mult = seats_multiplier(sub_wtp, sub_price, sigma)
            use_mult = intensity_multiplier(sub_wtp, sub_price, k, eps)
            rev += sub_price * seats_mult * use_mult * n

        # Premium Model API
        wtp_m = row["Model API"]
        prem = prem_price["Model API"]
        if wtp_m >= prem:
            use_mult_m = intensity_multiplier(wtp_m, prem, k, eps)
            rev += prem * use_mult_m * n

    return rev


def break_even_period(series_a, series_b):
    """
    First period index where series_b >= series_a. Returns None if never.
    """
    for i, (a, b) in enumerate(zip(series_a, series_b)):
        if b >= a:
            return i
    return None


# --------------------------------------------------
# Sidebar controls
# --------------------------------------------------
st.sidebar.header("Simulation setup")

T = st.sidebar.slider("Number of periods", min_value=5, max_value=24, value=10)

st.sidebar.subheader("Customer counts (t=0)")
ent = st.sidebar.number_input("Enterprise B2B customers", 1, 100000, 300, 10)
mid = st.sidebar.number_input("Mid-market B2B customers", 1, 100000, 700, 10)
ind = st.sidebar.number_input("Individual users", 1, 1000000, 4000, 100)

segments0 = pd.DataFrame({
    "segment": ["Enterprise B2B", "Mid-market B2B", "Individual"],
    "customers": [ent, mid, ind],
})

# A-la-carte prices
st.sidebar.subheader("A-la-carte prices (per period)")
price_datasets = st.sidebar.number_input("Datasets (a-la-carte)", 10, 10000, 900, 10)
price_modelapi = st.sidebar.number_input("Model API (a-la-carte)", 10, 20000, 1100, 10)
price_notebooks = st.sidebar.number_input("Notebooks (a-la-carte)", 10, 5000, 400, 10)
ala_prices = {
    "Datasets": price_datasets,
    "Model API": price_modelapi,
    "Notebooks": price_notebooks,
}

# Subscription prices
st.sidebar.subheader("Subscription price (all 3 services)")
sub_ent = st.sidebar.number_input("Enterprise B2B subscription", 10, 50000, 1900, 10)
sub_mid = st.sidebar.number_input("Mid-market B2B subscription", 10, 50000, 1000, 10)
sub_ind = st.sidebar.number_input("Individual subscription", 10, 50000, 140, 5)
subscription_price = {
    "Enterprise B2B": sub_ent,
    "Mid-market B2B": sub_mid,
    "Individual": sub_ind,
}

# Hybrid prices
st.sidebar.subheader("Hybrid pricing")
hyb_ent = st.sidebar.number_input("Hybrid sub (Datasets+Notebooks) – Enterprise", 10, 50000, 1300, 10)
hyb_mid = st.sidebar.number_input("Hybrid sub (Datasets+Notebooks) – Mid-market", 10, 50000, 700, 10)
hyb_ind = st.sidebar.number_input("Hybrid sub (Datasets+Notebooks) – Individual", 10, 50000, 100, 5)
hybrid_sub_price = {
    "Enterprise B2B": hyb_ent,
    "Mid-market B2B": hyb_mid,
    "Individual": hyb_ind,
}
hyb_prem = st.sidebar.number_input("Hybrid premium price (Model API)", 10, 20000, 1000, 10)
hybrid_premium_price = {"Model API": hyb_prem}

# Discovery uplift
st.sidebar.subheader("Discovery uplift per period (WTP learning)")
uplift_ala = st.sidebar.slider("A-la-carte uplift", 0.00, 0.20, 0.00, 0.01)
uplift_sub = st.sidebar.slider("Subscription uplift", 0.00, 0.20, 0.05, 0.01)
uplift_hyb = st.sidebar.slider("Hybrid uplift", 0.00, 0.30, 0.09, 0.01)

# Post-adoption growth
st.sidebar.subheader("Post-adoption growth (keeps curves from flattening)")
intensity_k = st.sidebar.slider("Usage intensity factor k", 0.0, 2.0, 0.6, 0.1)
intensity_eps = st.sidebar.slider("Intensity elasticity ε", 0.5, 2.0, 1.0, 0.1)
seat_sigma = st.sidebar.slider("B2B seat expansion σ", 0.0, 2.0, 0.7, 0.1)

# Customer & price growth
st.sidebar.subheader("Customer & price growth (optional)")
g_base = st.sidebar.slider("Base customer growth per period", 0.0, 0.10, 0.00, 0.01)
g_disc = st.sidebar.slider("Extra growth from discovery uplift", 0.0, 0.20, 0.05, 0.01)
p_index = st.sidebar.slider("Price indexation per period", 0.00, 0.10, 0.00, 0.01)

# --------------------------------------------------
# Main layout
# --------------------------------------------------
st.title("WTP Demo: A-la-carte vs Subscription vs Hybrid")

tab1, tab2, tab3 = st.tabs(
    ["1) Setup & WTP tables", "2) Prices & adoption rules", "3) Outcomes over time"]
)

# ---- Tab 1 ----
with tab1:
    st.subheader("Base WTP by segment × service (per period)")
    st.dataframe(DEFAULT_WTP.reset_index(), use_container_width=True)

    st.caption(
        "These are *willingness-to-pay* values (how much value customers get per period), "
        "not Databricks list prices. Discovery uplifts WTP slightly over time."
    )

# ---- Tab 2 ----
with tab2:
    st.subheader("t = 0 price cards and WTP comparison")

    t0 = DEFAULT_WTP.copy()
    t0_table = t0.reset_index()
    t0_table["A-la-carte: Datasets"] = ala_prices["Datasets"]
    t0_table["A-la-carte: Model API"] = ala_prices["Model API"]
    t0_table["A-la-carte: Notebooks"] = ala_prices["Notebooks"]
    t0_table["Subscription price"] = t0_table["segment"].map(subscription_price)
    t0_table["Hybrid sub (D+N)"] = t0_table["segment"].map(hybrid_sub_price)
    t0_table["Hybrid premium (Model API)"] = hybrid_premium_price["Model API"]

    st.dataframe(t0_table, use_container_width=True)

    st.markdown(
        """
**Adoption rules (simple & explainable):**

- **A-la-carte** → For each service: a customer buys if `WTP_service ≥ price_service`.  
- **Subscription** → A customer subscribes if `WTP_D + WTP_M + WTP_N ≥ subscription price`.  
- **Hybrid** →  
  - Subscribe to **Datasets + Notebooks** if `WTP_D + WTP_N ≥ hybrid sub price`, and  
  - buy **Model API** a-la-carte if `WTP_M ≥ premium price`.  

Post-adoption, if WTP grows further, we assume **higher usage intensity** and **more B2B seats**.
"""
    )

# ---- Tab 3 ----
with tab3:
    st.subheader("Strategy revenue over time")

    periods = list(range(T))
    rev_ala, rev_sub, rev_hyb = [], [], []

    # dynamic copies that can grow
    seg_dyn = segments0.copy()
    ala_dyn = ala_prices.copy()
    sub_dyn = subscription_price.copy()
    hyb_sub_dyn = hybrid_sub_price.copy()
    hyb_prem_dyn = hybrid_premium_price.copy()

    for t in periods:
        # WTP with discovery uplift per strategy
        wtp_ala_t = evolve_wtp(DEFAULT_WTP, uplift_ala, t)
        wtp_sub_t = evolve_wtp(DEFAULT_WTP, uplift_sub, t)
        wtp_hyb_t = evolve_wtp(DEFAULT_WTP, uplift_hyb, t)

        # Revenues with intensity + seats
        r_a = revenue_ala_carte(wtp_ala_t, ala_dyn, seg_dyn, intensity_k, intensity_eps)
        r_s = revenue_subscription(wtp_sub_t, sub_dyn, seg_dyn, seat_sigma, intensity_k, intensity_eps)
        r_h = revenue_hybrid(wtp_hyb_t, hyb_sub_dyn, hyb_prem_dyn, seg_dyn, seat_sigma, intensity_k, intensity_eps)

        rev_ala.append(r_a)
        rev_sub.append(r_s)
        rev_hyb.append(r_h)

        # ---- evolve customers (simple growth driven by discovery) ----
        disc_uplift = max(uplift_ala, uplift_sub, uplift_hyb)
        growth_rate = 1 + g_base + g_disc * disc_uplift
        seg_dyn["customers"] = (seg_dyn["customers"] * growth_rate).round().astype(int)

        # ---- price indexation ----
        for k_ in ala_dyn:
            ala_dyn[k_] = ala_dyn[k_] * (1 + p_index)
        for k_ in sub_dyn:
            sub_dyn[k_] = sub_dyn[k_] * (1 + p_index)
        for k_ in hyb_sub_dyn:
            hyb_sub_dyn[k_] = hyb_sub_dyn[k_] * (1 + p_index)
        hyb_prem_dyn["Model API"] = hyb_prem_dyn["Model API"] * (1 + p_index)

    df_ts = pd.DataFrame({
        "period": periods,
        "A-la-carte": rev_ala,
        "Subscription": rev_sub,
        "Hybrid": rev_hyb,
    })

    line = (
        alt.Chart(df_ts.melt("period", var_name="Strategy", value_name="Revenue"))
        .mark_line(point=True)
        .encode(
            x=alt.X("period:Q", title="Period"),
            y=alt.Y("Revenue:Q", title="Revenue (relative $)"),
            color=alt.Color("Strategy:N"),
        )
        .properties(height=360)
    )
    st.altair_chart(line, use_container_width=True)

    # Break-even metrics
    be_h_vs_s = break_even_period(rev_sub, rev_hyb)
    be_h_vs_a = break_even_period(rev_ala, rev_hyb)

    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            "Hybrid ≥ Subscription (break-even period)",
            value="—" if be_h_vs_s is None else be_h_vs_s,
        )
    with col2:
        st.metric(
            "Hybrid ≥ A-la-carte (break-even period)",
            value="—" if be_h_vs_a is None else be_h_vs_a,
        )

    st.download_button(
        "Download revenue time series (CSV)",
        data=df_ts.to_csv(index=False).encode("utf-8"),
        file_name="wtp_strategy_timeseries.csv",
        mime="text/csv",
    )

    