"""Komponen tampilan dan tata letak grafik bersama."""
import streamlit as st

PLOT_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(15, 23, 42, 0.6)",
    plot_bgcolor="rgba(15, 23, 42, 0.6)",
    margin=dict(l=45, r=25, t=80, b=45),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="left",
        x=0.0,
        bgcolor="rgba(15, 23, 42, 0.65)",
        bordercolor="rgba(148, 163, 184, 0.2)",
        borderwidth=1,
        font=dict(size=11),
    ),
)

PLOT_CONFIG = {
    "scrollZoom": True,
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["select2d", "lasso2d"],
}


def style_fig(fig, title: str | None = None, height: int = 420, top_margin: int = 85):
    """Terapkan tema gelap konsisten dengan legend horizontal di kiri atas."""
    upd = dict(**PLOT_LAYOUT)
    upd["margin"] = dict(l=48, r=25, t=top_margin, b=45)
    upd["height"] = height
    if title is not None:
        upd["title"] = dict(text=title, x=0.01, xanchor="left", y=0.97, font=dict(size=15))
    fig.update_layout(**upd)
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.14)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.14)")
    return fig


def banner(badge: str, title: str, subtitle: str, gradient: str = "#0f172a 0%, #1e3a8a 50%, #1e1b4b 100%"):
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, {gradient}); padding: 26px 30px; border-radius: 16px;
                border: 1px solid rgba(59,130,246,0.3); margin-bottom: 22px;">
        <span class="header-badge">{badge}</span>
        <h1 style="color:#ffffff; margin:8px 0; font-size:2.05rem; font-weight:800;">{title}</h1>
        <p style="font-size:1.02rem; color:#cbd5e1; margin:0; line-height:1.6;">{subtitle}</p>
    </div>""", unsafe_allow_html=True)


def card(label: str, value: str, note: str, color: str = "#00e676"):
    st.markdown(f"""
    <div class="metric-card">
        <span style="font-size:0.78rem; color:#9ca3af; text-transform:uppercase;">{label}</span>
        <h2 style="margin:4px 0; color:{color}; font-size:1.75rem; font-weight:800;">{value}</h2>
        <span style="font-size:0.78rem; color:#cbd5e1;">{note}</span>
    </div>""", unsafe_allow_html=True)


def missing(files):
    st.warning("File hasil notebook belum ada di repo: " + ", ".join(f"`{f}`" for f in files)
               + ". Upload dari folder Google Drive `TUBES_KB_KELOMPOK_6/models/` (lihat README).")


def fmt(x, n=4):
    try:
        return f"{float(x):.{n}f}"
    except (TypeError, ValueError):
        return "-"
