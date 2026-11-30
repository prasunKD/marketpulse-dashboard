import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import gaussian_kde
import streamlit as st
from analytics import CAMPAIGN,PRODUCT,CHANNEL
from ui import html,metrics,chart,bars,heading,download,TEAL,RUST

def filters(d):
    a,b,c=st.columns([2,1,1],vertical_alignment="bottom")
    campaign=a.selectbox("Campaign in focus",list(CAMPAIGN),index=5,format_func=CAMPAIGN.get,key="flt_focus")
    mask=pd.Series(True,index=d.index)
    active=[]
    with b.popover("Audience filters",icon=":material/tune:"):
        for field in ["Age","Income"]:
            lo,hi=int(d[field].min()),int(d[field].max())
            val=st.slider(field,lo,hi,(lo,hi),key="flt_"+field)
            mask &= d[field].between(*val)
            if val!=(lo,hi): active.append(f"{field} {val[0]:,}–{val[1]:,}")
        for field in ["Education","Marital_Status","Household","Segment"]:
            vals=st.multiselect(field.replace("_"," "),sorted(d[field].unique()),key="flt_"+field)
            if vals:
                mask &= d[field].isin(vals)
                active.extend(vals)
        dates=d.Dt_Customer.dt.date
        window=st.date_input("Enrolled between",(dates.min(),dates.max()),min_value=dates.min(),max_value=dates.max(),key="flt_dates")
        if len(window)==2:
            mask &= dates.between(*window)
            if window!=(dates.min(),dates.max()): active.append("Enrolment period")
        def reset():
            for key in list(st.session_state):
                if key.startswith("flt_"): del st.session_state[key]
        st.button("Reset filters",on_click=reset)
    cohort=d.loc[mask]
    with c: download("Export cohort",cohort,"cohort.csv")
    if active: st.caption(" · ".join(active)+f"  |  {len(cohort):,} customers")
    return cohort,campaign

def report(d,c):
    rates=d[list(CAMPAIGN)].mean()
    hits=d[list(CAMPAIGN)].sum()
    best=rates.idxmax()

    dots="".join('<i class="on"></i>' if i<round(100*rates[c]) else "<i></i>" for i in range(100))
    plate=f'<div class="plate"><div class="plate-label">Campaign in focus</div><div class="plate-title">{CAMPAIGN[c]}</div><div class="plate-number">{rates[c]:.1%}</div><div class="dotgrid" aria-hidden="true">{dots}</div><div class="plate-note">{hits[c]:,} of {len(d):,} customers accepted the offer.</div></div>'
    rows=""
    for col,name in CAMPAIGN.items():
        width=100*rates[col]/max(rates.max(),.0001)
        css="top" if col==best else ""
        rows+=f'<div class="ledger-row {css}"><span>{name}</span><span class="track"><i style="width:{width:.2f}%"></i></span><b>{rates[col]:.1%}</b><small>{hits[col]:,}</small></div>'
    report_panel=f'<div class="report"><h3 class="section-title">Campaign response</h3><div class="sub">Share of the current audience that accepted each offer.</div><div class="tiny">Offer · Acceptance rate · Count</div>{rows}</div>'
    html('<div class="spread">'+plate+report_panel+'</div>')
    metrics([("Customers",f"{len(d):,}","Filtered audience"),("Avg. income",f"${d.Income.mean():,.0f}","Per household"),("Avg. spending",f"${d.Total_Spending.mean():,.0f}","Across six products"),("Purchases",f"{d.Total_Purchases.sum():,}","Across three channels"),("Latest response",f"{d.Response.mean():.1%}","Latest offer")])
    st.caption(f"Across all six offers, {rates.mean():.1%} of customer–campaign opportunities resulted in acceptance. {d[list(CAMPAIGN)].any(axis=1).mean():.1%} of customers accepted at least one offer.")

def spending(d,c):
    a,b=st.columns([1.28,1])
    with a:
        heading("Income & spending","Each point represents one customer.")
        y=st.selectbox("Spending measure",["Total_Spending",*PRODUCT],format_func=lambda k:PRODUCT.get(k,"All products"),key="view_spend")
        trend=st.checkbox("Show fitted line",key="view_trend")
        data=d.assign(Outcome=d[c].map({0:"Declined",1:"Accepted"})).sort_values("Outcome",ascending=False)
        fig=px.scatter(data,x="Income",y=y,color="Outcome",hover_data=["ID","Age","Total_Spending"],opacity=.65,color_discrete_map={"Declined":"#93aaa8","Accepted":RUST},labels={y:PRODUCT.get(y,"Total spending")})
        fig.update_traces(marker_size=5)
        if d.Income.nunique()>1 and trend:
            x=np.array([d.Income.min(),d.Income.max()])
            fig.add_scatter(x=x,y=np.polyval(np.polyfit(d.Income,d[y],1),x),mode="lines",name="Linear fit")
        chart(fig)
        if d.Income.nunique()>1 and d[y].nunique()>1: st.caption(f"Income and spending have a Pearson correlation of {d.Income.corr(d[y]):.2f} in this audience.")
    with b:
        heading("Product spending")
        mode=st.radio("Aggregation",["Average","Total"],horizontal=True)
        totals=d[list(PRODUCT)].agg("mean" if mode=="Average" else "sum").rename(PRODUCT)
        bars(totals,"Spending ($)")
        st.caption(f"{totals.idxmax()} accounts for {totals.max()/totals.sum():.1%} of recorded spending." if totals.sum() else "No product spending recorded.")
    heading("Purchase channels")
    bars(d[list(CHANNEL)].sum().rename(CHANNEL),"Purchases")
    st.caption(f"Customers made an average of {d.NumWebVisitsMonth.mean():.1f} website visits in the recorded month.")

def audience(d):
    axes=["Income","Age","Total_Spending","Total_Purchases","Recency",*PRODUCT,*CHANNEL,"Education","Marital_Status","Household"]
    a,b=st.columns(2)
    with a:
        heading("Audience distribution")
        field=st.selectbox("Customer attribute",axes,format_func=lambda x:PRODUCT.get(x,CHANNEL.get(x,x.replace("_"," "))))
        if pd.api.types.is_numeric_dtype(d[field]):
            fig=px.histogram(d,x=field,histnorm="probability density",nbins=30)
            if d[field].nunique()>1:
                x=np.linspace(d[field].min(),d[field].max(),150)
                fig.add_scatter(x=x,y=gaussian_kde(d[field])(x),mode="lines",line_color=RUST)
            chart(fig)
        else: bars(d[field].value_counts(),"Customers")
    with b:
        heading("Household spending")
        by=st.selectbox("Compare groups",["Children","Marital_Status","Education"])
        fig=px.box(d,x=by,y="Total_Spending") if by=="Children" else px.violin(d,x=by,y="Total_Spending",box=True)
        chart(fig)
    heading("Product mix by education","Average recorded spending ($)")
    chart(px.imshow(d.groupby("Education")[list(PRODUCT)].mean().rename(columns=PRODUCT),text_auto=".0f",aspect="auto",color_continuous_scale=["#f0f0de",TEAL]))
    with st.expander("Correlations and spending distributions"):
        fields=["Income","Age","Total_Spending","Total_Purchases","Children","Recency","Response"]
        chart(px.imshow(d[fields].corr(),text_auto=".2f",zmin=-1,zmax=1,color_continuous_scale=["#c97967","#f8f6ee",TEAL],aspect="auto"),400)
        group=st.selectbox("Spending distribution by",["Education","Marital_Status"])
        fig=go.Figure()
        for name,g in d.groupby(group):
            fig.add_trace(go.Violin(x=g.Total_Spending,name=name,side="positive",orientation="h",points=False,spanmode="hard",line_color=TEAL))
        chart(fig.update_layout(showlegend=False))

def explorer(d):
    heading("Customer explorer")
    query=st.text_input("Find a customer ID",key="view_search")
    subset=d[d.ID.astype(str).str.contains(query,regex=False)]
    st.dataframe(subset[["ID","Segment","Age","Income","Total_Spending","Total_Purchases","Response"]],hide_index=True)
    download("Export search results",subset,"customer-search.csv")
    if subset.empty: return
    cid=st.selectbox("Customer profile",subset.ID,key="view_id")
    row=subset[subset.ID==cid].iloc[0]
    st.write(f"Customer {cid} · {row.Segment} · age {row.Age} · {row.Household.lower()}")
    bars(row[list(PRODUCT)].astype(float).rename(PRODUCT),"Spending ($)")
    st.table(pd.DataFrame({"Campaign":CAMPAIGN.values(),"Response":["Accepted" if row[c] else "Declined" for c in CAMPAIGN]}))

def render(d):
    d,c=filters(d)
    if d.empty:
        st.info("No customers match these filters. Open Audience filters to widen the cohort.")
        return
    report(d,c)
    section=st.radio("Explore the cohort",["Spending & channels","Audience analysis","Customer explorer"],horizontal=True,key="view_section")
    if section=="Spending & channels": spending(d,c)
    elif section=="Audience analysis": audience(d)
    else: explorer(d)
