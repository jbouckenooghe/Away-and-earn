"""Away & Earn: what could your apartment earn on Airbnb while you're traveling?

Run locally:  streamlit run app.py
"""
from datetime import date, timedelta
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import core

st.set_page_config(page_title="Away & Earn", page_icon="🧳", layout="wide")

INK, SEA, CLAY, SAND, PAPER, MUTED, LINE = "#2A211C", "#1F4E5F", "#A44A28", "#F4EEE6", "#FBF8F3", "#5A4D43", "#DCCFBF"
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,700&display=swap');
.stApp {{ background: {SAND}; font-family: 'DM Sans', sans-serif; color: {INK}; }}
.block-container {{ max-width: 1600px; padding-top: 1.6rem; }}
h1, h2, h3, h4 {{ font-family: 'DM Serif Display', serif !important; font-weight: 400 !important; color: {INK}; letter-spacing: 0; }}
p, li, label, .stMarkdown {{ font-size: 16px; }}
[data-testid="stWidgetLabel"] p {{ font-size: 16px !important; color: {MUTED}; }}
[data-testid="stCheckbox"] p {{ font-size: 16px !important; color: {INK}; }}
[data-testid="stExpander"] summary p {{ font-size: 16px; font-weight: 500; }}
.hero {{ font-family: 'DM Serif Display', serif; font-size: 40px; line-height: 1.07; margin: 0.2rem 0 0.4rem; }}
.hero em {{ color: {CLAY}; }}
.lead {{ font-size: 17px; color: {MUTED}; margin-bottom: 1.2rem; }}
.brand {{ font-family: 'DM Serif Display', serif; font-size: 54px; line-height: 1.1; margin-bottom: 6px; }}
.brand em {{ color: {CLAY}; }}
.card {{ background: {SEA}; color: {SAND}; border-radius: 14px; padding: 20px 26px 22px; }}
.card .big {{ font-family: 'DM Serif Display', serif; font-size: 60px; line-height: 1; margin: 4px 0 6px; }}
.card .row {{ display: flex; flex-wrap: wrap; gap: 36px; margin-top: 14px; }}
.card .num {{ font-family: 'DM Serif Display', serif; font-size: 26px; }}
.card .note {{ margin-top: 18px; opacity: .9; font-size: 15px; }}
.bar {{ height: 8px; background: rgba(244,238,230,.25); border-radius: 4px; margin-top: 14px; }}
.bar > div {{ height: 8px; background: #E3A06A; border-radius: 4px; }}
.tip {{ display: flex; justify-content: space-between; gap: 12px; padding: 13px 0; border-bottom: 1px solid {LINE}; font-size: 17px; }}
.tip b {{ font-family: 'DM Serif Display', serif; font-weight: 400; font-size: 23px; color: {SEA}; white-space: nowrap; }}
.info {{ position: relative; display: inline-block; cursor: help; color: {MUTED}; font-size: 15px; margin-left: 6px; outline: none; }}
.card .info {{ color: {SAND}; opacity: .85; }}
.info .bubble {{ visibility: hidden; opacity: 0; position: absolute; z-index: 20; left: 50%; transform: translateX(-50%); bottom: 135%;
  width: 260px; background: {INK}; color: {PAPER}; font-family: 'DM Sans', sans-serif; font-size: 14px; line-height: 1.45;
  padding: 10px 12px; border-radius: 8px; transition: opacity .15s; font-weight: 400; text-align: left; }}
.info:hover .bubble, .info:focus .bubble {{ visibility: visible; opacity: 1; }}
.split {{ display: flex; height: 56px; border-radius: 10px; overflow: hidden; font-weight: 700; margin: 10px 0 14px; }}
.split div {{ display: flex; align-items: center; justify-content: center; font-size: 15px; }}
.formula {{ display: flex; flex-wrap: wrap; align-items: center; gap: 14px; margin: 14px 0 6px; font-size: 17px; }}
.formula .box {{ padding: 4px 2px; line-height: 1.35; }}
.formula .box.model {{ background: {PAPER}; border: 1px solid {LINE}; border-radius: 12px; padding: 12px 18px; }}
.formula .box .sub {{ display: block; font-size: 14px; color: {MUTED}; }}
.splitlab {{ display: flex; gap: 0; font-size: 14px; line-height: 1.45; margin-bottom: 8px; }}
.splitlab > div {{ min-width: 0; }}
.splitlab > div > div {{ padding-right: 12px; }}
.formula .op {{ font-family: 'DM Serif Display', serif; font-size: 26px; color: {CLAY}; padding: 0 4px; }}
.small {{ color: {MUTED}; font-size: 15px; }}
div[data-testid="stExpander"] details {{ background: {PAPER}; border-color: {LINE}; border-radius: 12px; }}
[data-testid="stTab"], [data-testid="stTab"] p {{ font-size: 21px !important; font-weight: 400 !important; }}
[data-testid="stTab"] {{ padding: 8px 0 !important; margin-right: 48px !important; }}
[data-testid="stTab"]:first-child {{ padding-left: 0 !important; }}

header[data-testid="stHeader"], [data-testid="stToolbar"], footer {{ display: none !important; }}
.hero .u {{ font-style: italic; color: {CLAY}; }}
.found {{ background: #E5ECEC; color: {SEA}; border-radius: 10px; padding: 8px 12px; font-size: 15px; margin: -6px 0 8px; }}
.type {{ background: {PAPER}; border: 1px solid {LINE}; border-radius: 12px; padding: 18px 20px; font-size: 16px; line-height: 1.55; margin-bottom: 8px; }}
.type .tname {{ font-family: 'DM Serif Display', serif; font-size: 26px; color: {CLAY}; margin-bottom: 4px; }}
.card.withphoto {{ border-radius: 0 0 14px 14px; }}
.photo {{ height: 175px; border-radius: 14px 14px 0 0; background-size: cover; background-position: center; position: relative; margin-bottom: -12px; }}
.photo span {{ position: absolute; left: 18px; bottom: 24px; color: #fff; font-family: 'DM Serif Display', serif; font-size: 24px; text-shadow: 0 1px 8px rgba(0,0,0,.45); }}
.credit {{ font-size: 12px; color: {MUTED}; text-align: right; margin: 14px 0 -6px; position: relative; top: -2px; }}
[data-testid="stHeaderActionElements"] {{ display: none !important; }}
.card .kicker {{ font-size: 17px; opacity: .92; }}
.card .range {{ font-size: 16px; opacity: .9; margin-top: -2px; }}
.chg {{ margin: 14px 0 0; color: {SEA}; font-size: 16px; }}
.best {{ font-size: 16px; margin: 2px 0 10px; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 18px; font-size: 14px; color: {MUTED}; margin: 0 0 12px; }}
.legend .sw {{ display: inline-block; width: 14px; height: 14px; border-radius: 4px; vertical-align: -2px; margin-right: 2px; }}
.legend .dot {{ margin: 0 4px 0 0; }}
.dot {{ display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: {CLAY}; margin-left: 4px; vertical-align: middle; }}
.card .tangible {{ font-size: 18px; margin-top: 10px; }}
.cal {{ display: flex; flex-wrap: wrap; gap: 28px; margin: 6px 0 10px; }}
.month {{ flex: 1 1 300px; max-width: 420px; }}
.mname {{ font-family: 'DM Serif Display', serif; font-size: 20px; margin-bottom: 8px; }}
.grid {{ display: grid; grid-template-columns: repeat(7, minmax(0, 1fr)); gap: 4px; }}
.dow {{ font-size: 13px; color: {MUTED}; text-align: center; padding-bottom: 2px; }}
.day {{ aspect-ratio: 1 / 1; border-radius: 7px; font-size: 13px; display: flex; flex-direction: column; justify-content: space-between; padding: 5px 6px; box-sizing: border-box; }}
.day.off {{ color: #B9AA99; }}
.day.on b {{ font-size: 13px; font-weight: 700; text-align: right; }}
.st-key-tips [data-testid="stButtonGroup"] > div {{ flex-wrap: wrap !important; gap: 8px; }}
.st-key-tips button {{ font-size: 15px !important; padding: 8px 14px !important; border-radius: 4px !important; min-height: 44px; }}
.st-key-tips button p {{ font-size: 15px !important; }}

</style>""", unsafe_allow_html=True)


def info(text: str) -> str:
    """A small ⓘ that shows an explanation on hover (desktop) or tap (phone)."""
    return f'<span class="info" tabindex="0">ⓘ<span class="bubble">{text}</span></span>'


def eur(v: float) -> str:
    return f"€{v:,.0f}"


def style(fig, h=320):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PAPER,
                      font=dict(family="DM Sans, sans-serif", size=14, color=INK), showlegend=False)
    fig.update_xaxes(gridcolor=LINE, zeroline=False)
    fig.update_yaxes(gridcolor=LINE, zeroline=False)
    return fig


price_model, book_model, META = core.load()
HOODS = META["hoods"]
st.markdown('<div class="brand">Away <em>&amp;</em> Earn</div>', unsafe_allow_html=True)
tab_calc, tab_model, tab_data = st.tabs(["Calculator", "How it works", "The data"])

# ---------------------------------------------------------------- calculator
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


def calendar_html(nd: pd.DataFrame) -> str:
    """The trip as real month calendars; each night colored by what it is expected to earn."""
    if nd.empty:
        return ""
    lo, hi = nd["earn"].min(), nd["earn"].max()
    by_date = {r.date: r for r in nd.itertuples()}
    first, last = nd["date"].min(), nd["date"].max()
    out, y, m = [], first.year, first.month
    while (y, m) <= (last.year, last.month):
        d0 = date(y, m, 1)
        cells = ['<div class="dow">' + x + '</div>' for x in ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"]]
        cells += ['<div></div>'] * d0.weekday()
        d = d0
        while d.month == m:
            r = by_date.get(d)
            if r is None:
                cells.append(f'<div class="day off">{d.day}</div>')
            else:
                t = 0.5 if hi == lo else (r.earn - lo) / (hi - lo)
                bg = f"rgba(31,78,95,{0.18 + 0.82 * t:.2f})"
                fg = PAPER if t > 0.45 else INK
                mark = '<i class="dot"></i>' if r.busy else ""
                has_ev = isinstance(r.event, str)
                ev = f" · {r.event}" if has_ev else ""
                ring = f";box-shadow:inset 0 0 0 2px {CLAY}" if has_ev else ""
                cells.append(f'<div class="day on" style="background:{bg};color:{fg}{ring}" title="{d:%a %d %b}{ev}: €{r.price:.0f} × {r.prob * 100:.0f}% = €{r.earn:.0f}">'
                             f'<span>{d.day}{mark}</span><b>€{r.earn:.0f}</b></div>')
            d += timedelta(days=1)
        out.append(f'<div class="month"><div class="mname">{MONTHS[m - 1]} {y}</div><div class="grid">{"".join(cells)}</div></div>')
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return '<div class="cal">' + "".join(out) + "</div>"


with tab_calc:
    photo = core.D / "photos"
    st.markdown('<div class="hero">What can your place earn <em class="u">while you\'re away</em>?</div>', unsafe_allow_html=True)
    st.markdown('<div class="lead">Fill in your travel dates and a few things about your place. You get an estimate based on about 4,400 Airbnb listings in Antwerp, Ghent and Brussels.</div>', unsafe_allow_html=True)
    left, gap, right = st.columns([1, 0.08, 1.35])

    with left:
        st.subheader("When are you away?")
        today = date.today()
        default = (max(today, date(2027, 7, 12)), max(today, date(2027, 7, 12)) + timedelta(days=14))
        dates = st.date_input("Leaving and coming back", value=default, min_value=today, max_value=today + timedelta(days=730), format="DD/MM/YYYY")
        budget = st.number_input("Roughly what will the trip cost? (optional, €)", min_value=0, value=0, step=100,
                                 help="Leave it at 0 if you don't know yet. If you fill it in, we'll show how much of your trip your place pays for.")

        st.subheader("Your place")
        city = st.selectbox("City", ["Ghent", "Antwerp", "Brussels"])
        address = st.text_input("Street and number", placeholder={"Ghent": "e.g. Veldstraat 10", "Antwerp": "e.g. Meir 50", "Brussels": "e.g. Rue Neuve 20"}[city],
                                help="We only use it to find where your place is. It is not stored.")
        lat = lon = None
        hood_opts = sorted([n for n, h in HOODS[city].items() if h["n"] >= 5])
        hood = None
        if address.strip():
            hit = core.geocode(address.strip(), city)
            if hit:
                found = core.neighborhood_of(city, hit[0], hit[1])
                if found:
                    lat, lon, hood = hit[0], hit[1], found
                    km = core.km_between(lat, lon, *core.CENTER[city])
                    st.markdown(f'<div class="found">Found it: <b>{hood}</b>, {km:.1f} km from the center.</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="small">That address seems to be outside {city}. Pick your neighborhood instead:</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="small">We couldn\'t find that address. Pick your neighborhood instead:</div>', unsafe_allow_html=True)
        if hood is None:
            hood = st.selectbox("Neighborhood", hood_opts, index=hood_opts.index("Binnenstad") if "Binnenstad" in hood_opts else 0)
            if hood not in HOODS[city] or HOODS[city][hood]["n"] < 5:
                hood = hood_opts[0]
        ptype = st.segmented_control("It's a…", ["Apartment", "House", "Loft"], default="Apartment") or "Apartment"
        c1, c2 = st.columns(2)
        bedrooms = c1.number_input("Bedrooms", 0, 6, 2, help="0 = studio")
        bathrooms = c2.number_input("Bathrooms", 1, 4, 1, help="A room with a shower or a bath.")
        guests = c1.number_input("Max. guests", 1, 12, 4, help="How many people can stay over.")
        beds = max(1, round(guests / 2))  # not asked: Airbnb counts beds of any size, so we derive it from the guests
        extra_toilet = st.checkbox("Separate extra toilet", help="A toilet outside the bathroom. Airbnb counts it as half a bathroom.")

        st.subheader("What it has")
        chosen = []
        cols = st.columns(2)
        defaults = {"Wifi", "Kitchen", "Washing machine"}
        for i, label in enumerate(core.TOP_AMENITIES):
            if cols[i % 2].checkbox(label, value=label in defaults, key=f"am_{label}"):
                chosen.append(label)
        with st.expander("More amenities and house rules"):
            cols = st.columns(2)
            more = [a for a in core.AMENITIES if a not in core.TOP_AMENITIES]
            for i, label in enumerate(more):
                if cols[i % 2].checkbox(label, value=label in {"Heating", "TV"}, key=f"am_{label}"):
                    chosen.append(label)
            min_nights = st.selectbox("Minimum stay", [1, 2, 3, 5, 7], index=1, format_func=lambda n: f"{n} night" + ("s" if n > 1 else ""))
        rating = 4.8  # a new host has no reviews yet: we use the typical score in the data

    with right:
        pic = core.D / "photos" / f"{city.lower()}.jpg"
        if pic.exists():
            import base64
            credits = json.load(open(core.D / "photos" / "credits.json")) if (core.D / "photos" / "credits.json").exists() else {}
            b64 = base64.b64encode(pic.read_bytes()).decode()
            focus = {"Brussels": "center 100%", "Antwerp": "center 60%", "Ghent": "center 72%"}[city]
            credit = f'<div class="credit">Photo: {credits[city]}</div>' if credits.get(city) else ""
            st.markdown(f'<div class="photo" style="background-image:url(data:image/jpeg;base64,{b64});background-position:{focus}"><span>{hood}, {city}</span></div>{credit}', unsafe_allow_html=True)
        if not isinstance(dates, (tuple, list)) or len(dates) < 2 or dates[1] <= dates[0]:
            st.info("Pick the day you leave and the day you come back.")
            st.stop()
        start, end = dates[0], dates[1]
        base_apt = dict(city=city, neighborhood=hood, type=ptype, bedrooms=int(bedrooms), bathrooms=float(bathrooms) + (0.5 if extra_toilet else 0),
                        beds=int(beds), guests=int(guests), min_nights=int(min_nights), rating=float(rating), amenities=chosen, lat=lat, lon=lon)
        if hood not in HOODS[city]:
            base_apt["neighborhood"] = hood_opts[0]
        tips = core.what_if(base_apt, start, end, top=5)
        tip_labels = {f"{t}  +{eur(g)}": t for t, g in tips}
        picked = [tip_labels[k] for k in st.session_state.get("tips", []) or [] if k in tip_labels]
        apt = core.apply_changes(base_apt, picked)
        res = core.trip([apt], start, end)[0]
        base_income = core.trip([base_apt], start, end)[0]["income"] if picked else res["income"]
        lo_r, hi_r = core.precision_band(apt, start, end)
        nd = res["nights"]
        n = len(nd)
        booked = nd["prob"].sum()

        def r50(v):
            return 50 * round(v / 50) if v >= 500 else 10 * round(v / 10)

        budget_line = ""
        if budget:
            cover = res["income"] / budget * 100
            budget_line = (f'<div style="font-size:18px;margin-top:14px">That covers <b>{cover:.0f}%</b> of your {eur(budget)} trip.</div>'
                           f'<div class="bar"><div style="width:{min(cover, 100):.0f}%"></div></div>')
        st.markdown(f"""
<div class="card{' withphoto' if pic.exists() else ''}">
  <div class="kicker">Your {n} nights away could bring in {info("For every night you're away: the predicted price × the chance that night gets booked, added up. Airbnb's fees and cleaning costs are not included.")}</div>
  <div class="big">{eur(res['income'])}</div>
  <div class="range">likely between {eur(r50(res['income'] * lo_r))} and {eur(r50(res['income'] * hi_r))} {info("If we train the models again on slightly different data, the estimate for the same place usually stays within this range. Great photos and quick replies can put you above it.")}</div>
  <div class="tangible">That's about <b>{eur(res['income'] / max(n, 1))}</b> for every day you're away.</div>
  {budget_line}
  <div class="row">
    <div><div class="num">{eur(res['avg_price'])}</div>per night {info("Predicted by the price model from your place's features, adjusted for the season and for prices rising over time.")}</div>
    <div><div class="num">{booked:.0f} of {n}</div>nights likely booked {info("Predicted by the booking model from how often similar places were really booked, adjusted for the week of the year and the day of the week.")}</div>
  </div>
</div>""", unsafe_allow_html=True)

        # quick wins, right under the amount so the effect is visible at once
        if picked:
            st.markdown(f'<div class="chg">With your {len(picked)} change{"s" if len(picked) > 1 else ""}: <b>+{eur(res["income"] - base_income)}</b> compared to now</div>', unsafe_allow_html=True)
        n_list = sum(v["final"] for v in META["prep"]["cities"].values())
        st.markdown(f"### Recommended for your place {info('These recommendations come from the models, not from general tips. We add each change to your place, run both models again on your dates and rank the changes by extra income. The models learned these effects from what similar listings earn. Only changes you can make without renovating are included.')}",
                    unsafe_allow_html=True)
        if tips:
            best_t, best_g = tips[0]
            st.markdown(f'<div class="best">Based on {n_list:,} listings in the data, the change that adds the most for your trip is <b>{best_t.lower()}</b> (about <b>+{eur(best_g)}</b>). Tap one or more to see the new amount:</div>', unsafe_allow_html=True)
            st.pills("Recommended changes", list(tip_labels), selection_mode="multi", key="tips", label_visibility="collapsed")
        else:
            st.markdown('<div class="small">We couldn\'t find a quick change that adds income for these dates.</div>', unsafe_allow_html=True)

        events = sorted({e for e in nd["event"] if isinstance(e, str)})
        notes = []
        if events:
            notes.append(f"Your trip overlaps with the <b>{', '.join(events)}</b>. In past years Airbnbs in {city} were already busy in that period, so the festival does not add many extra stays in the data; it may push prices up, but daily prices are not in the data.")
        if nd["busy"].any():
            notes.append("Busy weeks are the weeks in which the most guests stayed in your city over the last three years. In those weeks the booking chance is higher, and that is already included in the amount.")
        if res["years_ahead"] > 0.05:
            notes.append(f"Prices rise about {res['growth'] * 100:.0f}% a year, so that is included too.")
        st.markdown(f"### Your trip, night by night {info('Darker nights are expected to earn more: weekends and busy weeks get booked more often. Hover a night to see the price and the booking chance.')}",
                    unsafe_allow_html=True)
        st.markdown(calendar_html(nd), unsafe_allow_html=True)
        legend = ['<span><span class="sw" style="background:rgba(31,78,95,.25)"></span><span class="sw" style="background:rgba(31,78,95,1)"></span> less → more income</span>']
        if nd["busy"].any():
            legend.append('<span><i class="dot"></i> busy week</span>')
        if any(isinstance(e, str) for e in nd["event"]):
            legend.append(f'<span><span class="sw" style="box-shadow:inset 0 0 0 2px {CLAY}"></span> {", ".join(sorted({e for e in nd["event"] if isinstance(e, str)}))}</span>')
        st.markdown('<div class="legend">' + "".join(legend) + "</div>", unsafe_allow_html=True)
        if notes:
            st.markdown("".join(f'<div class="small" style="margin-bottom:6px">{t}</div>' for t in notes), unsafe_allow_html=True)

        pt = core.place_type(apt, res["price_now"])
        n_city = pt["by_city"][city]
        st.markdown(f"""### Places like yours {info("We grouped all listings into types with k-means clustering, based on size, price, comfort and location. Nobody told the algorithm which groups to find. Your place is matched to the closest group.")}
<div class="type"><div class="tname">{pt['name']}</div>
<div>Your place belongs to this group, together with <b>{n_city:,}</b> other listings in {city}. A typical one has {pt['median_bedrooms']:.0f} bedroom{'s' if pt['median_bedrooms'] != 1 else ''},
sleeps {pt['median_guests']:.0f}, asks <b>{eur(pt['median_price'])}</b> a night and is booked about <b>{pt['median_occ'] * 100:.0f}%</b> of the year.</div></div>""", unsafe_allow_html=True)
        st.write("")

        with st.expander("Why this price?"):
            base, parts = core.explain_price(apt)
            small = sum(v for v in parts.values() if abs(v) < 2)
            parts = {k: v for k, v in sorted(parts.items(), key=lambda kv: -abs(kv[1])) if abs(v) >= 2}
            if abs(small) >= 0.5:
                parts["Other features"] = small
            season_adj = res["avg_price"] - res["price_now"] + (0 if abs(small) >= 0.5 else small)
            names = ["Typical<br>listing"] + [k.replace(" ", "<br>", 1) for k in parts] + ["Season &<br>growth", "Your<br>night"]
            vals = [base] + list(parts.values()) + [season_adj, 0]
            fig = go.Figure(go.Waterfall(orientation="v", x=names, y=vals, measure=["absolute"] + ["relative"] * (len(parts) + 1) + ["total"],
                                         increasing=dict(marker_color=SEA), decreasing=dict(marker_color="#E3A06A"), totals=dict(marker_color=INK),
                                         connector=dict(line=dict(color=LINE)),
                                         text=[eur(base)] + [("+" if v >= 0 else "−") + eur(abs(v)) for v in vals[1:-1]] + [eur(res["avg_price"])],
                                         textposition="outside", hoverinfo="skip"))
            cum = np.cumsum(vals[:-1])
            fig.update_yaxes(tickprefix="€", range=[min(cum.min(), base) * 0.8, max(cum.max(), base) * 1.1])
            fig.update_xaxes(tickfont=dict(size=12), tickangle=0)
            fig.update_traces(cliponaxis=False)
            st.markdown(f'<div class="small">Start from a typical listing and follow the steps: each bar shows how one feature pushes your price up (blue) or down (orange). {info("These are SHAP values from the price model. They always add up exactly to the prediction.")}</div>', unsafe_allow_html=True)
            st.plotly_chart(style(fig, 420), width="stretch", config={"displayModeBar": False})

        with st.expander(f"Compare neighborhoods in {city}"):
            hd = core.by_neighborhood(apt, start, end)
            geo = json.load(open(core.D / f"{city.lower()}.geojson"))
            lats = [HOODS[city][n]["lat"] for n in hd.neighborhood]
            lons = [HOODS[city][n]["lon"] for n in hd.neighborhood]
            fig = px.choropleth_map(hd, geojson=geo, locations="neighborhood", featureidkey="properties.neighbourhood", color="income",
                                    color_continuous_scale=["#E9DED0", "#8FB0B9", SEA], hover_name="neighborhood", map_style="carto-positron",
                                    center=dict(lat=float(np.median(lats)), lon=float(np.median(lons))), zoom={"Antwerp": 10.8, "Ghent": 10.9, "Brussels": 11.0}[city],
                                    opacity=0.55, hover_data={"income": ":,.0f", "price": ":,.0f", "listings": True, "neighborhood": False},
                                    labels={"income": "Earnings (€)", "price": "Price / night (€)", "listings": "Listings"})
            fig.update_traces(marker_line_color="#FFFFFF", marker_line_width=1.2)
            big = hd.sort_values("listings", ascending=False).head(12)
            fig.add_trace(go.Scattermap(lat=[HOODS[city][n]["lat"] for n in big.neighborhood], lon=[HOODS[city][n]["lon"] for n in big.neighborhood],
                                        mode="text", text=list(big.neighborhood), textfont=dict(size=12, color=INK), hoverinfo="skip", showlegend=False))
            pin_lat = apt.get("lat") or HOODS[city][apt["neighborhood"]]["lat"]
            pin_lon = apt.get("lon") or HOODS[city][apt["neighborhood"]]["lon"]
            fig.add_trace(go.Scattermap(lat=[pin_lat], lon=[pin_lon], mode="markers+text", marker=dict(size=16, color=CLAY),
                                        text=["Your place"], textposition="top right", textfont=dict(size=13, color=CLAY), hoverinfo="skip", showlegend=False))
            fig.update_layout(coloraxis_colorbar=dict(title="", tickprefix="€"))
            fig = style(fig, 500)
            st.markdown(f'<div class="small">The same place and dates in every neighborhood. Darker means more income; the orange dot is your place. {info("Each neighborhood uses the typical location of its listings. Areas with few listings are less certain.")}</div>', unsafe_allow_html=True)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            best = hd.sort_values("income", ascending=False).head(3)
            st.markdown("Highest: " + ", ".join(f"**{r.neighborhood}** ({eur(r.income)})" for r in best.itertuples()))

    st.markdown('<div class="small" style="margin-top:40px">Estimates from public Inside Airbnb data (September 2026). Not financial advice, and short-term rental rules differ per city, so check yours first.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- how it works
with tab_model:
    pm, bm, se = META["price"], META["booking"], META["season"]
    st.markdown('<div class="hero">How it <em>works</em></div>', unsafe_allow_html=True)
    st.markdown('<div class="lead">Two machine learning models do the work. One predicts what a night costs, the other how likely it is to be booked.</div>', unsafe_allow_html=True)
    st.markdown(f"""<div class="formula"><div style="font-size:17px">For every night of your trip:</div>
<div class="box model"><b>Price model</b><span class="sub">regression · € per night</span></div><div class="op">×</div>
<div class="box model"><b>Booking model</b><span class="sub">classification · chance the night is booked</span></div><div class="op">→</div>
<div class="box">add up all nights</div><div class="op">=</div>
<div class="box" style="color:{SEA}"><b>expected earnings</b></div></div>
<div class="small">Both predictions are adjusted for each night: the week of the year and the day of the week (for the booking chance), and the season and yearly price growth (for the price).</div>""", unsafe_allow_html=True)

    rp, rb = pm["results"]["LightGBM"], bm["results"]["LightGBM"]
    ta, tp = np.array(pm["test_scatter"]["actual"]), np.array(pm["test_scatter"]["pred"])
    within = lambda t: (np.abs(tp - ta) / ta <= t).mean() * 100
    rank = pd.Series(ta).rank().corr(pd.Series(tp).rank())
    better = (1 - rp["test_mae"] / pm["results"]["Neighborhood median"]["test_mae"]) * 100

    st.header("1. Split the data")
    sp = pm["split"]
    tot = sum(sp.values())
    st.markdown(f"""A model is only useful if it works on apartments it has never seen. So the {tot:,} listings are split in three, and every listing lands in exactly one part.
<div class="split"><div style="flex:{sp['train']} 1 0;background:{SEA};color:{PAPER}">Train · {sp['train']:,}</div>
<div style="flex:{sp['val']} 1 0;background:#C98A4B">Validation · {sp['val']:,}</div><div style="flex:{sp['test']} 1 0;background:{INK};color:{PAPER}">Test · {sp['test']:,}</div></div>
<div class="splitlab"><div style="flex:{sp['train']} 1 0"><div><b>Train (70%)</b><br>The models learn the patterns here.</div></div>
<div style="flex:{sp['val']} 1 0"><div><b>Validation (15%)</b><br>Tune the settings, decide when to stop adding trees, pick the best model.</div></div>
<div style="flex:{sp['test']} 1 0"><div><b>Test (15%)</b><br>Opened once, at the very end, for an honest score.</div></div></div>""",
                unsafe_allow_html=True)

    st.header("2. Comparing four models")
    st.markdown("We start simple and only add complexity when it makes the predictions better. Every model is trained on the same data; the winner is picked on the validation set.")

    def table(res, cols, fmt, better):
        winner = max(res, key=lambda k: res[k][cols[0]]) if better == "high" else min(res, key=lambda k: res[k][cols[0]])
        rows = []
        idea = {"Neighborhood median": "Baseline: no learning", "Overall booking rate": "Baseline: no learning",
                "Linear regression": "One straight-line effect per feature", "Logistic regression": "One straight-line effect per feature",
                "Random forest": "Many independent trees, averaged", "LightGBM": "Trees in a row, each fixing the last one's mistakes"}
        for k, v in res.items():
            rows.append({"Model": ("🏆 " if k == winner else "") + k, "How it works": idea[k], "Validation": fmt(v[cols[0]]), "Test": fmt(v[cols[1]])})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("Price model", help="Regression. Score: mean absolute error, the average number of euros a prediction is off. Lower is better.")
    table(pm["results"], ["val_mae", "test_mae"], lambda x: f"€{x:.0f} off", "low")
    r = pm["results"]
    ta, tp = np.array(pm["test_scatter"]["actual"]), np.array(pm["test_scatter"]["pred"])
    within = lambda t: (np.abs(tp - ta) / ta <= t).mean() * 100
    rank = pd.Series(ta).rank().corr(pd.Series(tp).rank())
    st.markdown(f"""<div class="small">On the test set, LightGBM is off by €{r["LightGBM"]["test_mae"]:.0f} a night on average, {(1 - r["LightGBM"]["test_mae"] / r["Neighborhood median"]["test_mae"]) * 100:.0f}% less than the baseline, and explains {r["LightGBM"]["test_r2"] * 100:.0f}% of the price differences (R²).
For {within(0.2):.0f}% of the apartments the predicted price is within 20% of the real one ({within(0.3):.0f}% within 30%).
It is best at comparing: it puts places in almost the same order from cheap to expensive as reality (rank correlation {rank:.2f}, where 1 is perfect).
That is what the recommendations and the neighborhood map rely on.</div>""", unsafe_allow_html=True)
    st.subheader("Booking model", help="Classification. Score: AUC, how well the model separates booked nights from free nights. 0.5 is guessing, 1.0 is perfect.")
    table(bm["results"], ["val_auc", "test_auc"], lambda x: f"AUC {x:.2f}", "high")
    r = bm["results"]
    st.markdown(f'<div class="small">On average the predicted booking chance is {r["LightGBM"]["test_mae_pp"]:.0f} percentage points from a listing\'s real occupancy, against {r["Overall booking rate"]["test_mae_pp"]:.0f} for the baseline.</div>', unsafe_allow_html=True)

    cvd = json.load(open(core.M / "cv.json"))
    st.subheader("Double-checked with 5-fold cross-validation", help="One split can be lucky. So we split the non-test listings into 5 parts, trained every model 5 times and scored it each time on the part it had not seen.")
    c1, c2 = st.columns(2)
    for col, part, unit, better in [(c1, "price", "€ off per night (lower is better)", "low"), (c2, "booking", "AUC (higher is better)", "high")]:
        names = list(cvd[part])
        means = [cvd[part][k]["mean"] for k in names]
        sds = [cvd[part][k]["std"] for k in names]
        fig = go.Figure(go.Scatter(x=means, y=names, mode="markers", error_x=dict(type="data", array=sds, color=MUTED, thickness=2, width=6),
                                   marker=dict(size=13, color=[CLAY if k == cvd[f"{part}_winner"] else SEA for k in names]),
                                   hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
        fig.update_xaxes(title=unit)
        fig.update_yaxes(autorange="reversed")
        col.plotly_chart(style(fig, 260), width="stretch", config={"displayModeBar": False})
    pw, bw = cvd["price"]["LightGBM"], cvd["booking"]
    wins = sum(1 for i in range(cvd["folds"]) if min(cvd["price"], key=lambda k: cvd["price"][k]["folds"][i]) == "LightGBM")
    st.markdown(f"""<div class="small">Dots are the average over the 5 folds, lines the spread. LightGBM is the most accurate price model in {wins} of the {cvd['folds']} folds and on average
(€{pw['mean']:.1f} ± {pw['std']:.1f} off per night). For the booking chance, LightGBM ({bw['LightGBM']['mean']:.3f}) and random forest
({bw['Random forest']['mean']:.3f}) are close; LightGBM is slightly better on average, so we keep it.</div>""", unsafe_allow_html=True)

    st.header("3. How the model learns")
    st.markdown(f"Gradient boosting adds one small tree at a time, and every tree corrects the errors of the ones before. Press ▶ to see the price model's predictions for all {len(pm['convergence']['actual'])} test apartments move toward their real price.")
    conv = pm["convergence"]
    lim = [0, max(max(conv["actual"]), 600)]
    frames = []
    for f in conv["frames"]:
        frames.append(go.Frame(data=[go.Scatter(x=conv["actual"], y=f["pred"], mode="markers", marker=dict(color=SEA, size=6, opacity=0.5))],
                               name=str(f["trees"]), layout=go.Layout(title_text=f"{f['trees']} tree{'s' if f['trees'] > 1 else ''} · average error €{f['mae']:.0f}")))
    f0 = conv["frames"][0]
    fig = go.Figure(data=[go.Scatter(x=conv["actual"], y=f0["pred"], mode="markers", marker=dict(color=SEA, size=6, opacity=0.5)),
                          go.Scatter(x=lim, y=lim, mode="lines", line=dict(color=CLAY, dash="dash"), hoverinfo="skip")], frames=frames)
    fig.update_layout(title_text=f"{f0['trees']} tree · average error €{f0['mae']:.0f}", title_font=dict(family="DM Serif Display", size=22),
                      updatemenus=[dict(type="buttons", x=1, y=1.16, xanchor="right", bgcolor=CLAY, font=dict(color=PAPER, size=15), showactive=False,
                                        buttons=[dict(label="▶ Play", method="animate", args=[None, dict(frame=dict(duration=550, redraw=True), fromcurrent=False, transition=dict(duration=300))])])],
                      sliders=[dict(active=0, y=-0.08, currentvalue=dict(prefix="Trees: "), steps=[dict(label=fr.name, method="animate", args=[[fr.name], dict(mode="immediate", frame=dict(duration=0, redraw=True))]) for fr in frames])])
    fig.update_xaxes(title="real price per night", range=lim, tickprefix="€")
    fig.update_yaxes(title="predicted", range=lim, tickprefix="€")
    fig = style(fig, 520)
    fig.update_layout(margin=dict(t=80, b=80))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    cv = pm["curve"]
    st.subheader("Training and validation error", help="Early stopping: we keep adding trees while the validation error improves, and stop once it has not improved for 150 trees.")
    fig = go.Figure([go.Scatter(x=cv["iters"], y=cv["train"], name="training", line=dict(color=SEA, width=3)),
                     go.Scatter(x=cv["iters"], y=cv["val"], name="validation", line=dict(color="#C98A4B", width=3))])
    fig.add_vline(x=cv["best_iteration"], line_dash="dash", line_color=CLAY,
                  annotation_text=f"best: {cv['best_iteration']} trees", annotation_position="top right")
    fig.update_xaxes(title="number of trees")
    fig.update_yaxes(title="average error (€)", tickprefix="€")
    fig = style(fig, 330)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.markdown('<div class="small">The training error keeps falling, because the model keeps memorizing the training data. The validation error levels off: more trees no longer help on new apartments. That is where we stop, to avoid overfitting.</div>', unsafe_allow_html=True)

    st.header("4. What drives the price")
    nice = {"bedrooms": "Bedrooms", "accommodates": "Guests", "neighborhood": "Neighborhood", "review_scores_rating": "Guest rating",
            "min_nights": "Minimum stay", "bathrooms_n": "Bathrooms", "km_to_center": "Distance to center", "property_group": "Property type",
            "city": "City", "beds": "Beds", "latitude": "Latitude", "longitude": "Longitude"}
    nice.update({v: k for k, v in core.AMENITIES.items()})
    imp = pd.Series(pm["importance"]).rename(index=nice).sort_values(ascending=True).tail(14)
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=SEA, hovertemplate="%{y}: ±€%{x:.1f}<extra></extra>"))
    fig.update_xaxes(title="average effect on the price (€, mean |SHAP|)", tickprefix="€")
    st.markdown("Mean absolute SHAP value on the test set: how many euros each feature moves the price, on average.")
    st.plotly_chart(style(fig, 440), width="stretch", config={"displayModeBar": False})

    st.header("5. Checking the booking chance")
    cb = bm["calibration"]
    fig = go.Figure([go.Scatter(x=[0, 0.7], y=[0, 0.7], mode="lines", line=dict(color=CLAY, dash="dash"), hoverinfo="skip"),
                     go.Scatter(x=cb["pred"], y=cb["obs"], mode="markers+lines", marker=dict(color=SEA, size=11), line=dict(color=SEA),
                                hovertemplate="predicted %{x:.0%} → real %{y:.0%}<extra></extra>")])
    fig.update_xaxes(title="predicted booking chance", tickformat=".0%")
    fig.update_yaxes(title="real occupancy", tickformat=".0%")
    c1, c2 = st.columns([1.2, 1])
    c1.plotly_chart(style(fig, 330), width="stretch", config={"displayModeBar": False})
    c2.markdown("""Test apartments grouped by their predicted booking chance. If the model says 40%, those apartments were indeed booked about 40% of the year: the dots follow the dashed line.

**How we made it realistic.** Airbnb's calendar marks nights as "unavailable", which looks like "booked". A model trained on that scored well (AUC 0.81), but it hardly matched how often places were really booked (correlation 0.21): hosts also block dates for themselves. So the booking model learns from real stays instead, estimated from guest reviews.""")

    st.header("6. Seasons and rising prices")
    fig = go.Figure()
    wk_dates = [date(2027, 1, 4) + timedelta(days=7 * w) for w in range(52)]
    for c, col in zip(["Ghent", "Antwerp", "Brussels"], [CLAY, SEA, "#C98A4B"]):
        fig.add_trace(go.Scatter(x=wk_dates, y=[se[c]["demand_week"][str(w)] for w in range(52)], name=c, line=dict(color=col, width=3),
                                 hovertemplate=c + ", week of %{x|%d %b}: %{y:.2f}<extra></extra>"))
    fig.add_hline(y=1, line_color=LINE)
    fig.update_xaxes(tickformat="%b", dtick="M1")
    fig.update_yaxes(title="demand (1 = average week)")
    fig = style(fig, 320)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.12))
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.subheader("Busy and quiet weeks", help="Number of guest stays per week over the last three years, from review dates (guests review a few days after they leave). This follows real bookings.")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        ev = se["Ghent"]["event_check"]["stays_vs_rest_of_summer"]
        st.markdown(f'<div class="small">Ghent and Antwerp peak in July and August; Brussels, a business city, stays much flatter. During the Gentse Feesten, Ghent had about as many Airbnb stays as in the rest of the summer ({ev[0]:.2f}× in 2025, {ev[1]:.2f}× in 2026): the city is already full. The calendar in the app still marks the festival.</div>', unsafe_allow_html=True)
    with c2:
        st.subheader("Prices rise over time", help="Same listings, compared between the March and September 2026 snapshots, then converted to a yearly rate.")
        rows = [{"City": c, "Growth per year": f"{se[c]['annual_growth'] * 100:.1f}%", "Based on": se[c]["growth_basis"]} for c in ["Antwerp", "Ghent", "Brussels"]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.markdown(f'<div class="small">Shorter comparisons mostly measure the season: prices of the same Antwerp listings were {(se["Antwerp"]["price_season"]["7"] - 1) * 100:.0f}% higher in summer than in September, while in Brussels, a business city, they were {(1 - se["Brussels"]["price_season"]["7"]) * 100:.0f}% lower. The app applies these seasonal effects too, and the yearly growth is added for every month after September 2026.</div>', unsafe_allow_html=True)

    st.header("7. Types of places (unsupervised learning)")
    ct = json.load(open(core.M / "clusters.json"))["types"]
    st.markdown("""The calculator also tells you which *type* of place yours is. These types were not defined by us: **k-means clustering** grouped all
listings by size, price, comfort and location, without any labels. That is unsupervised learning, next to the two supervised models above.""")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("How many groups?", help="The silhouette score measures how well separated the groups are (higher is better). We keep the number of groups with the best score.")
        ks = sorted(int(k) for k in ct["k_scores"])
        fig = go.Figure(go.Scatter(x=ks, y=[ct["k_scores"][str(k)]["silhouette"] for k in ks], mode="lines+markers",
                                   line=dict(color=SEA, width=3), marker=dict(size=10)))
        fig.add_vline(x=ct["k"], line_dash="dash", line_color=CLAY, annotation_text=f"chosen: {ct['k']} groups")
        fig.update_xaxes(title="number of groups (k)", dtick=1)
        fig.update_yaxes(title="silhouette score")
        st.plotly_chart(style(fig, 300), width="stretch", config={"displayModeBar": False})
    with c2:
        st.subheader("The groups in 2-D", help="Each dot is a listing, projected onto the two directions with the most variation (principal component analysis).")
        pal = [SEA, CLAY, "#C98A4B", "#8FB0B9", INK, "#6B8F71"]
        fig = go.Figure()
        for p in ct["profiles"]:
            m = [i for i, t in enumerate(ct["pca"]["type"]) if t == p["id"]]
            fig.add_trace(go.Scatter(x=[ct["pca"]["x"][i] for i in m], y=[ct["pca"]["y"][i] for i in m], mode="markers", name=p["name"],
                                     marker=dict(size=6, opacity=0.6, color=pal[p["id"] % len(pal)])))
        fig.update_xaxes(title="component 1", showticklabels=False)
        fig.update_yaxes(title="component 2", showticklabels=False)
        fig = style(fig, 300)
        fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    prof = pd.DataFrame([{"Type": p["name"], "Listings": p["n"], "Bedrooms": f"{p['median_bedrooms']:.0f}", "Guests": f"{p['median_guests']:.0f}",
                          "Price / night": eur(p["median_price"]), "Booked": f"{p['median_occ'] * 100:.0f}%", "Houses": f"{p['share_house'] * 100:.0f}%"}
                         for p in ct["profiles"]])
    st.dataframe(prof, hide_index=True, width="stretch")
    st.markdown('<div class="small">Medians per group. Location turned out not to separate the groups much: size and type of building do.</div>', unsafe_allow_html=True)

    st.subheader("Zones within each city", help="K-means on the coordinates only. Used to explore the cities; the predictions use the exact coordinates instead.")
    st.markdown('<div class="small">A second k-means, on the coordinates alone, splits each city into zones where listings cluster together. Big official neighborhoods, like Ghent\'s Binnenstad, turn out to hold several zones. The model itself uses each listing\'s exact coordinates, so it learns these differences directly; the zones are for exploring, not for predicting.</div>', unsafe_allow_html=True)
    zc = st.segmented_control("City", ["Ghent", "Antwerp", "Brussels"], default="Ghent", key="zone_city", label_visibility="collapsed") or "Ghent"
    zd = json.load(open(core.M / "clusters.json"))["zones"][zc]
    gz = core.geo(zc)
    pal = [SEA, CLAY, "#C98A4B", "#8FB0B9", INK, "#6B8F71", "#B5651D", "#4F6D7A", "#9C6644", "#3D5A80", "#E3A06A", "#7A9E7E"]
    fig = go.Figure(go.Choroplethmap(geojson=gz, locations=[f["properties"]["neighbourhood"] for f in gz["features"]], featureidkey="properties.neighbourhood",
                                     z=[0] * len(gz["features"]), colorscale=[[0, "#EFE7DC"], [1, "#EFE7DC"]], showscale=False,
                                     marker_line_color="#CDBFAE", marker_line_width=1, hoverinfo="location"))
    pts = zd["points"]
    fig.add_trace(go.Scattermap(lat=pts["lat"], lon=pts["lon"], mode="markers", marker=dict(size=5, color=[pal[z % len(pal)] for z in pts["zone"]], opacity=0.75),
                                hoverinfo="skip"))
    fig.add_trace(go.Scattermap(lat=[z["lat"] for z in zd["zones"]], lon=[z["lon"] for z in zd["zones"]], mode="text",
                                text=[eur(z["median_price"]) for z in zd["zones"]], textfont=dict(size=14, color=INK),
                                hovertext=[f"{z['n']} listings · median {eur(z['median_price'])}" for z in zd["zones"]], hoverinfo="text"))
    lat0 = float(np.median(pts["lat"])); lon0 = float(np.median(pts["lon"]))
    fig.update_layout(map=dict(style="white-bg", center=dict(lat=lat0, lon=lon0), zoom={"Antwerp": 11, "Ghent": 11.2, "Brussels": 11.2}[zc]))
    st.plotly_chart(style(fig, 520), width="stretch", config={"displayModeBar": False})
    st.markdown('<div class="small">Each color is one zone; the labels show the median price per night of its listings.</div>', unsafe_allow_html=True)

    st.header("8. How precise is the estimate?")
    unc = json.load(open(core.M / "bootstrap" / "info.json"))
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("For a typical place like yours", help="Bootstrap: we retrained both models 15 times, each on a resampled version of the training data, and looked at how much the prediction moves.")
        st.markdown(f"""The range below the amount comes from retraining both models {unc['n']} times on slightly different (resampled) data.
If we train the models again on slightly different data, the estimate for the same place usually changes by less than **{unc['median_relative_width'] * 50:.0f}%**.
So the estimate is solid for an average host with a place like yours.""")
    with c2:
        st.subheader("Your own result depends on you", help=f"Real earnings (asking price × estimated occupancy) of test apartments, divided by what the models predicted. For 8 out of 10 test apartments the ratio was between {unc['host_spread_80'][0]:.1f}× and {unc['host_spread_80'][1]:.1f}×.")
        st.markdown(f"""Real hosts with similar places earn different amounts: for half of them, between about **{unc['host_spread_50'][0]:.1f}×** and **{unc['host_spread_50'][1]:.1f}×** our estimate.
Part of that is the host (photos, reviews, quick replies), part is that real occupancy can only be estimated from reviews.""")
    occ = unc["mean_occupancy"]
    st.markdown(f"""**On the safe side.** Occupancy is estimated from reviews, assuming roughly half of the guests write one; not every guest does.
Our average occupancy is {occ['Antwerp'] * 100:.0f}% in Antwerp, {occ['Ghent'] * 100:.0f}% in Ghent and {occ['Brussels'] * 100:.0f}% in Brussels,
while AirROI, a commercial data provider that tracks calendars daily, reports about 41% for Antwerp and 50% for Brussels.
So real earnings may well be higher than our estimate, and both sources rank the cities the same way.""")

    st.header("Limitations")
    st.markdown("""- Airbnb shows **asking prices**, not what guests paid, and the earnings leave out Airbnb's fees and cleaning costs.
- **Square meters** are not used: most hosts don't fill them in, so the model can't learn from them. Bedrooms, bathrooms and guests capture the size instead.
- Inside Airbnb never estimates more than 70% occupancy (about 255 nights a year), so for very popular places the real number may be higher.
- Price growth is measured over six months only; older snapshots in the archive have no prices.
- Short-term rental rules differ per city. Check yours before renting out your place.
- **Next step:** retrain every quarter when Inside Airbnb publishes new data. The scripts in the `pipeline` folder on GitHub make that a matter of minutes.""")

# ---------------------------------------------------------------- data
with tab_data:
    pr, sm = META["prep"]["cities"], META["summary"]
    st.markdown('<div class="hero">The <em>data</em></div>', unsafe_allow_html=True)
    st.markdown('<div class="lead">Everything comes from <a href="https://insideairbnb.com/get-the-data/">Inside Airbnb</a>, an independent project that publishes public Airbnb listings: each apartment\'s features and price, plus a calendar that says for every day of the coming year whether the place is still available.</div>', unsafe_allow_html=True)
    c = st.columns(4)
    c[0].metric("Listings used", f"{sum(v['final'] for v in pr.values()):,}", help="Entire apartments and houses that were active in the last year.")
    c[1].metric("Antwerp", f"{pr['Antwerp']['final']:,}")
    c[2].metric("Ghent", f"{pr['Ghent']['final']:,}")
    c[3].metric("Brussels", f"{pr['Brussels']['final']:,}")

    st.header("From raw listings to training data")
    funnel = pd.DataFrame({"step": ["All listings", "Entire home or apartment", "Active in the last year", "After removing extreme prices"],
                           **{cty: [pr[cty]["raw"], pr[cty]["entire"], pr[cty]["active"], pr[cty]["final"]] for cty in pr}})
    funnel["Total"] = funnel[["Antwerp", "Ghent", "Brussels"]].sum(axis=1)
    st.dataframe(funnel, hide_index=True, width="stretch")
    st.markdown("""- **Only entire homes**: the app is about renting out your whole place while you're away. A private room in a home where the host stays is a different market, with different prices and guests, so including those rooms would make the predictions worse.
- **Only active listings**: at least one review in the last 12 months and not blocked all year.
- **Extreme prices removed**: the cheapest and most expensive 1% per city, which are mostly errors or luxury outliers.
- **Amenities**: Airbnb's free-text list (100+ items) was turned into 28 yes/no columns, like *dishwasher* or *balcony*.
- **The calendar** was used for the difference between weekdays (Friday and Saturday nights get booked more) and for our first version of the booking model.
- **Review dates** (not the review texts) show how many guests stayed each week; that gives the busy and quiet weeks and each listing's real occupancy.
- **Distance to the center** was computed from each listing's coordinates (feature engineering). In the app, your address is turned into coordinates the same way.""")

    st.header("Prices per night")
    fig = go.Figure()
    bins = list(range(0, 500, 25))
    for cty, col in zip(["Ghent", "Antwerp", "Brussels"], [CLAY, SEA, "#C98A4B"]):
        fig.add_trace(go.Scatter(x=[b + 12.5 for b in bins], y=sm["price_hist"][cty], name=cty, line=dict(color=col, width=3, shape="spline")))
    fig.update_xaxes(title="price per night (€)", tickprefix="€")
    fig.update_yaxes(title="listings")
    fig = style(fig, 320)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.markdown(" · ".join(f"**{cty}** median {eur(sm['price_quantiles'][cty][2])}" for cty in ["Antwerp", "Ghent", "Brussels"]))

    st.header("What the models look at")
    st.markdown("""- **Location:** city, neighborhood, exact coordinates, distance to the center
- **Size:** bedrooms, bathrooms, beds, guests, property type
- **Offer:** 28 amenities, minimum stay
- **Reputation:** guest rating
- **Time:** week of the year and weekday (for the booking chance), season and yearly growth (for the price)""")

    st.header("A look at the cleaned data")
    st.markdown('<div class="small">A random sample of 400 listings. Sort by clicking a column.</div>', unsafe_allow_html=True)
    st.dataframe(pd.read_csv(core.D / "sample_clean.csv"), hide_index=True, width="stretch", height=380)
    st.markdown('<div class="small">Source files: listings and calendars of 20–25 September 2026, earlier listings of March and June 2026 for price growth, and the review dates for seasonality. Inside Airbnb data is shared under CC BY 4.0.</div>', unsafe_allow_html=True)
