"""Charts for the analysis tab. Input is always a table of district, department and count."""
import altair as alt
import pandas as pd

BAR_COLOR = "#0b6b5d"
SHADES = ["#eef6f4", "#0b6b5d"]     # Tek renk: açık az, koyu çok
MIN_DISTRICT_TOTAL = 100            # Az şikayeti olan ilçede yüzde yanıltıcı olur


def department_bars(summary: pd.DataFrame) -> alt.LayerChart:
    totals = summary.groupby("department", as_index=False)["count"].sum()
    base = alt.Chart(totals).encode(
        y=alt.Y("department:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200, ticks=False, domain=False)),
        x=alt.X("count:Q", title=None, axis=None),
        tooltip=[alt.Tooltip("department:N", title="Birim"), alt.Tooltip("count:Q", title="Şikayet")])
    bars = base.mark_bar(color=BAR_COLOR, cornerRadiusEnd=4, height=18)
    return (bars + base.mark_text(align="left", dx=5).encode(text="count:Q")).properties(
        height=28 * len(totals) + 10)


def district_shares(summary: pd.DataFrame) -> pd.DataFrame:
    """Share of each department inside a district, so big and small districts compare fairly."""
    table = summary.pivot_table(index="district", columns="department", values="count",
                                aggfunc="sum", fill_value=0)
    table = table[(table.sum(axis=1) >= MIN_DISTRICT_TOTAL) & (table.index != "Bilinmiyor")]
    shares = table.div(table.sum(axis=1), axis=0)
    return shares.reset_index().melt("district", var_name="department", value_name="share")


def district_heatmap(summary: pd.DataFrame) -> alt.LayerChart:
    shares = district_shares(summary)
    base = alt.Chart(shares).encode(
        x=alt.X("district:N", title=None, axis=alt.Axis(labelAngle=-35, labelOverlap=False, orient="top", ticks=False, domain=False)),
        y=alt.Y("department:N", title=None, axis=alt.Axis(labelLimit=200, ticks=False, domain=False)),
        tooltip=[alt.Tooltip("district:N", title="İlçe"), alt.Tooltip("department:N", title="Birim"),
                 alt.Tooltip("share:Q", title="Pay", format=".0%")])
    cells = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("share:Q", scale=alt.Scale(range=SHADES), legend=None))
    # Koyu hücrede beyaz, açık hücrede koyu yazı
    limit = shares["share"].max() * 0.75
    labels = base.mark_text().encode(
        text=alt.Text("share:Q", format=".0%"),
        color=alt.condition(alt.datum.share > limit, alt.value("white"), alt.value("#26323a")))
    return (cells + labels).properties(height=32 * shares["department"].nunique() + 30)
