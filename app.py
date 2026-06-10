import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import plotly.io as pio
from plotly.subplots import make_subplots

# ── Global Theme ──────────────────────────────────────
pio.templates["dark_custom"] = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#1a1a2e",
        font=dict(color="#e0e0e0", size=12),
        xaxis=dict(gridcolor="#2a2a3e", linecolor="#444",
                   tickcolor="#e0e0e0", color="#e0e0e0"),
        yaxis=dict(gridcolor="#2a2a3e", linecolor="#444",
                   tickcolor="#e0e0e0", color="#e0e0e0"),
        legend=dict(bgcolor="rgba(0,0,0,0.3)", bordercolor="#444",
                    font=dict(color="#e0e0e0"))
    )
)
pio.templates.default = "dark_custom"

# ── Page Config ───────────────────────────────────────
st.set_page_config(
    page_title="E-Commerce Segmentation",
    page_icon="🛒",
    layout="wide"
)

# ── Load Data ─────────────────────────────────────────
@st.cache_data
def load_data():
    rfm     = pd.read_csv("data/processed/rfm_segments.csv")
    summary = pd.read_csv("data/processed/segment_summary.csv")
    return rfm, summary

rfm, summary = load_data()

COLORS = {
    "High Value":      "#FFD700",
    "Loyal Customers": "#4CAF50",
    "Recent Buyers":   "#2196F3",
    "Lost Customers":  "#F44336"
}

# ── Sidebar ───────────────────────────────────────────
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3081/3081559.png", width=60)
    st.title("E-Commerce\nSegmentation")
    st.markdown("---")

    selected_segments = st.multiselect(
        "Filter Segments:",
        options=list(COLORS.keys()),
        default=list(COLORS.keys())
    )

    st.markdown("---")
    st.markdown(f"**Total Customers:** {len(rfm):,}")
    st.markdown(f"**Total Revenue:** R${rfm['monetary'].sum():,.0f}")
    st.markdown(f"**Algorithm:** K-Means (K=4)")
    st.markdown(f"**Features:** Recency, Frequency, Monetary")
    st.markdown("---")
    st.markdown("Built by **Prince Rawal**")
    st.markdown("B.E. Computer Engineering")
    st.markdown("Python | SQL | Scikit-learn | Streamlit")

# ── Filter ────────────────────────────────────────────
rfm_f   = rfm[rfm["segment"].isin(selected_segments)]
summary_f = summary[summary["segment"].isin(selected_segments)]

# ── Title ─────────────────────────────────────────────
st.title("🛒 E-Commerce Customer Segmentation")
st.markdown("**RFM Analysis + K-Means Clustering | 93,357 Customers | Olist Brazil 2016–2018**")
st.markdown("---")

# ── Metric Cards ──────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Customers",  f"{len(rfm):,}")
c2.metric("Total Revenue",    f"R${rfm['monetary'].sum():,.0f}")
c3.metric("Avg Order Value",  f"R${rfm['monetary'].mean():.0f}")
c4.metric("Segments",         "4")
c5.metric("Avg Recency",      f"{rfm['recency'].mean():.0f} days")
st.markdown("---")

# ── Tabs ──────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Segment Overview",
    "📊 RFM Distribution",
    "💰 Revenue Analysis",
    "📋 Strategy & Recommendations"
])

# ════════════════════════════════════════════════════
# TAB 1 — SEGMENT OVERVIEW
# ════════════════════════════════════════════════════
with tab1:
    st.subheader("Customer Segment Overview")
    st.markdown("K-Means clustering identified 4 distinct customer segments based on RFM scores.")

    # Segment cards
    cols = st.columns(4)
    icons = {
        "High Value":      "💎",
        "Loyal Customers": "⭐",
        "Recent Buyers":   "🛍️",
        "Lost Customers":  "😴"
    }
    for col, (_, row) in zip(cols, summary.iterrows()):
        seg = row["segment"]
        col.markdown(f"""
        <div style='background:#1a1a2e; border:1px solid {COLORS[seg]};
                    border-radius:10px; padding:15px; text-align:center'>
            <h2 style='color:{COLORS[seg]}'>{icons[seg]}</h2>
            <h4 style='color:{COLORS[seg]}'>{seg}</h4>
            <p style='color:#e0e0e0'><b>{row['customers']:,}</b> customers</p>
            <p style='color:#e0e0e0'>{row['customer_pct']}% of base</p>
            <p style='color:#aaa'>Avg R${row['avg_monetary']:.0f}</p>
            <p style='color:#aaa'>{row['avg_recency']:.0f} days ago</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        fig = px.pie(
            summary, values="customers", names="segment",
            title="Customer Distribution by Segment",
            color="segment",
            color_discrete_map=COLORS,
            hole=0.4
        )
        fig.update_layout(
            height=400,
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e0e0e0")
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.bar(
            summary.sort_values("revenue_pct", ascending=True),
            x="revenue_pct", y="segment",
            orientation="h",
            title="Revenue Contribution by Segment (%)",
            color="segment",
            color_discrete_map=COLORS,
            text="revenue_pct"
        )
        fig2.update_traces(texttemplate="%{text}%", textposition="outside")
        fig2.update_layout(
            height=400, showlegend=False,
            plot_bgcolor="#1a1a2e",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e0e0e0")
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Segment profile table
    st.subheader("Segment Profiles")
    display_df = summary[[
        "segment","customers","customer_pct",
        "avg_recency","avg_frequency","avg_monetary","revenue_pct"
    ]].copy()
    display_df.columns = [
        "Segment","Customers","% of Base",
        "Avg Recency (days)","Avg Frequency","Avg Monetary (R$)","Revenue %"
    ]
    st.dataframe(display_df, use_container_width=True, hide_index=True)

# ════════════════════════════════════════════════════
# TAB 2 — RFM DISTRIBUTION
# ════════════════════════════════════════════════════
with tab2:
    st.subheader("RFM Score Distribution by Segment")

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=("Recency Distribution",
                        "Frequency Distribution",
                        "Monetary Distribution")
    )

    for seg, color in COLORS.items():
        if seg not in selected_segments:
            continue
        data = rfm_f[rfm_f["segment"] == seg]

        fig.add_trace(go.Box(
            y=data["recency"], name=seg,
            marker_color=color, showlegend=True
        ), row=1, col=1)

        fig.add_trace(go.Box(
            y=data["frequency"], name=seg,
            marker_color=color, showlegend=False
        ), row=1, col=2)

        fig.add_trace(go.Box(
            y=data["monetary"], name=seg,
            marker_color=color, showlegend=False
        ), row=1, col=3)

    fig.update_layout(
        height=500,
        plot_bgcolor="#1a1a2e",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e0e0e0"),
        legend=dict(bgcolor="rgba(0,0,0,0.3)",
                    font=dict(color="#e0e0e0"))
    )
    fig.update_yaxes(gridcolor="#2a2a3e", color="#e0e0e0")
    st.plotly_chart(fig, use_container_width=True)

    # Scatter plot — Recency vs Monetary
    st.subheader("Recency vs Monetary — Customer Map")
    sample = rfm_f.sample(min(5000, len(rfm_f)), random_state=42)
    fig2 = px.scatter(
        sample,
        x="recency", y="monetary",
        color="segment",
        color_discrete_map=COLORS,
        opacity=0.5,
        title="Customer Map — Recency vs Monetary Value",
        labels={"recency": "Recency (days)",
                "monetary": "Monetary Value (R$)"},
        hover_data=["frequency"]
    )
    fig2.update_layout(
        height=500,
        plot_bgcolor="#1a1a2e",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e0e0e0")
    )
    st.plotly_chart(fig2, use_container_width=True)

# ════════════════════════════════════════════════════
# TAB 3 — REVENUE ANALYSIS
# ════════════════════════════════════════════════════
with tab3:
    st.subheader("Revenue Analysis by Segment")

    col1, col2 = st.columns(2)
    with col1:
        rev_data = summary[summary["segment"].isin(selected_segments)]
        fig = px.bar(
            rev_data.sort_values("total_revenue", ascending=True),
            x="total_revenue", y="segment",
            orientation="h",
            title="Total Revenue by Segment",
            color="segment",
            color_discrete_map=COLORS,
            text="total_revenue"
        )
        fig.update_traces(
            texttemplate="R$%{text:,.0f}",
            textposition="outside"
        )
        fig.update_layout(
            height=400, showlegend=False,
            plot_bgcolor="#1a1a2e",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e0e0e0")
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.scatter(
            summary,
            x="customer_pct", y="revenue_pct",
            color="segment", size="avg_monetary",
            color_discrete_map=COLORS,
            text="segment",
            title="Customers % vs Revenue % — Value Quadrant",
            labels={
                "customer_pct": "% of Customers",
                "revenue_pct":  "% of Revenue"
            }
        )
        fig2.add_shape(
            type="line", x0=0, x1=100, y0=0, y1=100,
            line=dict(dash="dash", color="gray")
        )
        fig2.update_traces(textposition="top center")
        fig2.update_layout(
            height=400,
            plot_bgcolor="#1a1a2e",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e0e0e0"),
            showlegend=False
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Monetary distribution histogram
    fig3 = px.histogram(
        rfm_f[rfm_f["monetary"] < 1000],
        x="monetary", color="segment",
        color_discrete_map=COLORS,
        nbins=50, barmode="overlay",
        opacity=0.7,
        title="Monetary Value Distribution by Segment (R$0–1000)",
        labels={"monetary": "Order Value (R$)"}
    )
    fig3.update_layout(
        height=400,
        plot_bgcolor="#1a1a2e",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e0e0e0")
    )
    st.plotly_chart(fig3, use_container_width=True)

# ════════════════════════════════════════════════════
# TAB 4 — STRATEGY
# ════════════════════════════════════════════════════
with tab4:
    st.subheader("Business Strategy by Segment")
    st.markdown("Actionable recommendations for each customer segment.")

    strategies = {
        "High Value": {
            "icon":    "💎",
            "color":   "#FFD700",
            "profile": "2.6% of customers, 18.2% of revenue. High spenders but low frequency.",
            "actions": [
                "Offer exclusive VIP membership or loyalty program",
                "Early access to new products and premium categories",
                "Personal account manager for high-value orders",
                "Targeted upsell on complementary premium products"
            ],
            "kpi": "Goal: Increase purchase frequency from 1.0 to 1.5x"
        },
        "Loyal Customers": {
            "icon":    "⭐",
            "color":   "#4CAF50",
            "profile": "3% of customers, 5.2% of revenue. Buy most frequently.",
            "actions": [
                "Reward with points-based loyalty program",
                "Send personalized product recommendations",
                "Offer referral bonuses — they are your best advocates",
                "Bundle deals to increase average order value"
            ],
            "kpi": "Goal: Increase average order value from R$290 to R$400"
        },
        "Recent Buyers": {
            "icon":    "🛍️",
            "color":   "#2196F3",
            "profile": "54.3% of customers, 44.2% of revenue. Bought recently but only once.",
            "actions": [
                "Send follow-up email within 30 days of purchase",
                "Offer 10% discount on second purchase",
                "Cross-sell related products from same category",
                "Build habit — subscription or repeat purchase nudge"
            ],
            "kpi": "Goal: Convert 15% from 1 purchase to 2+ purchases"
        },
        "Lost Customers": {
            "icon":    "😴",
            "color":   "#F44336",
            "profile": "40.1% of customers, 32.4% of revenue. Haven't bought in 387 days.",
            "actions": [
                "Win-back campaign with 20% discount code",
                "Survey to understand why they stopped buying",
                "Showcase new products and categories added",
                "Last attempt: high-value offer before writing off"
            ],
            "kpi": "Goal: Reactivate 5% = ~1,872 customers = R$250k revenue"
        }
    }

    for seg, info in strategies.items():
        if seg not in selected_segments:
            continue
        with st.expander(
            f"{info['icon']} {seg} — {info['profile']}",
            expanded=True
        ):
            col1, col2 = st.columns([2, 1])
            with col1:
                st.markdown("**Recommended Actions:**")
                for action in info["actions"]:
                    st.markdown(f"• {action}")
            with col2:
                seg_data = summary[summary["segment"] == seg].iloc[0]
                st.metric("Customers",    f"{seg_data['customers']:,}")
                st.metric("Avg Monetary", f"R${seg_data['avg_monetary']:.0f}")
                st.metric("Avg Recency",  f"{seg_data['avg_recency']:.0f} days")
            st.info(f"🎯 **{info['kpi']}**")