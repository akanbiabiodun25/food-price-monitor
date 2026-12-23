import altair as alt
import pandas as pd
import streamlit as st
from analysis import load, monthly_changes, pca

st.set_page_config(page_title="North-east Food Price Monitor", layout="wide")
data = st.cache_data(load)()

st.title("North-east Food Price Monitor")
st.caption("Retail prices in naira for Borno and Yobe markets. Source: World Food Programme via HDX (CC BY-IGO).")

states = st.sidebar.multiselect("States", ["Borno", "Yobe"], ["Borno", "Yobe"])
foods = sorted(data.commodity.unique())
food = st.sidebar.selectbox("Food", foods, index=foods.index("Rice (local)"))
first, last = data.date.min().date(), data.date.max().date()
start, end = st.sidebar.slider("Months", first, last, (first, last), format="MMM YYYY")
if not states:
    st.info("Choose at least one state in the sidebar.")
    st.stop()
d = data[data.admin1.isin(states) & data.date.between(pd.Timestamp(start), pd.Timestamp(end))]
f = d[d.commodity == food]
if f.empty:
    st.info("No prices for this choice. Widen the month range.")
    st.stop()
unit = f.unit.iloc[0]

trend, gaps, together, patterns = st.tabs(["Price trend", "Market gaps", "What moves together", "PCA"])

with trend:
    t = f.groupby(["date", "admin1"], as_index=False).price.median()
    st.altair_chart(alt.Chart(t).mark_line(point=True).encode(
        x=alt.X("date:T", title=None), y=alt.Y("price:Q", title=f"Median ₦ per {unit}"),
        color=alt.Color("admin1:N", title="State"), tooltip=["date:T", "admin1", "price"]),
        width="stretch")

with gaps:
    options = sorted(f.date.unique(), reverse=True)
    month = st.selectbox("Month", options, format_func=lambda x: pd.Timestamp(x).strftime("%B %Y"))
    g = f[f.date == month].groupby(["market", "admin1"], as_index=False).price.median().sort_values("price")
    lo, hi = g.iloc[0], g.iloc[-1]
    st.write(f"{len(g)} markets reported. Lowest: **{lo.market}**, ₦{lo.price:,.0f}. "
             f"Highest: **{hi.market}**, ₦{hi.price:,.0f}. Price per {unit}.")
    st.altair_chart(alt.Chart(g).mark_bar().encode(
        x=alt.X("price:Q", title="₦"), y=alt.Y("market:N", sort="x", title=None),
        color=alt.Color("admin1:N", title="State")), width="stretch")
    st.caption("A gap is not profit: transport, losses, quality and security are not included.")

changes = monthly_changes(d)
usable = changes.dropna(how="all")
usable = usable.loc[:, usable.notna().all() & (usable.std() > 0)]
enough = len(usable) >= 12 and usable.shape[1] >= 3

with together:
    if not enough:
        st.info("Choose at least 13 months to compare movements.")
    else:
        corr = usable.corr()
        long = corr.rename_axis("a").reset_index().melt("a", var_name="b", value_name="r")
        st.altair_chart(alt.Chart(long).mark_rect().encode(
            x=alt.X("a:N", title=None), y=alt.Y("b:N", title=None),
            color=alt.Color("r:Q", scale=alt.Scale(scheme="blueorange", domain=[-1, 1])),
            tooltip=["a", "b", alt.Tooltip("r:Q", format=".2f")]).properties(height=600),
            width="stretch")
        st.write(f"Closest to **{food}** in monthly price changes:")
        if food in corr:
            st.dataframe(corr[food].drop(food).sort_values(ascending=False).head(5).round(2))

with patterns:
    if not enough:
        st.info("Choose at least 13 months to run PCA.")
    else:
        share, loadings, error, n = pca(usable)
        st.caption(f"Exploratory: {usable.shape[1]} foods, {n} monthly changes. Not a forecast.")
        k = st.slider("Components to keep", 1, min(10, len(share)), 3)
        a, b = st.columns(2)
        a.metric("Variation explained", f"{share[:k].sum():.1f}%")
        b.metric("Reconstruction error", f"{error[k-1]:.1f}%")
        st.bar_chart(pd.DataFrame({"% of variation": share[:10]}, index=range(1, len(share[:10]) + 1)))
        pc = st.selectbox("Component loadings", list(loadings.columns[:k]))
        st.bar_chart(loadings[pc])
