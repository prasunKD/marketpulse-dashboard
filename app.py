from pathlib import Path
import streamlit as st
from analytics import load_data,segment
from ui import html,header
import overview
import workspaces

st.set_page_config(page_title="Marketpulse · Campaign intelligence",page_icon="◧",layout="wide")
root=Path(__file__).parent
html("<style>"+(root/"assets/styles.css").read_text(encoding="utf-8-sig")+"</style>")
data,quality=st.cache_data(load_data)(root/"marketing_campaign.csv")
pages={"Campaign performance":("analytics","Explore campaign effectiveness and understand the customers behind every conversion."),"ROI by segment":("grid_view","Compare the cost of reaching each audience with the return from its responses."),"Response predictor":("tune","Estimate how a customer profile would respond to the latest campaign."),"Budget simulator":("account_balance_wallet","Allocate your budget and compare the projected returns across audiences.")}
state=st.session_state
state.setdefault("page",next(iter(pages)))
# Preserve widget values while their workspace is hidden.
for key in list(state):
    if key.startswith(("flt_","sim_","roi_","prof_","view_")):
        state[key]=state[key]
with st.sidebar:
    html('<div class="wordmark"><i><b></b><b></b><b></b></i>Marketpulse</div><div class="brand-sub">Marketing intelligence<br>& customer analytics</div><div class="brand-credit">Made by<br>Prasun Kumar Das<br>MDS202622</div><div class="rail-label">Analysis workspace</div>')
    for title,(icon,_) in pages.items():
        st.button(title,icon=f":material/{icon}:",type="primary" if state.page==title else "secondary",on_click=lambda p=title:state.update(page=p),key="nav_"+icon)
    html('<div class="rail-foot"><b>Customer Personality Analysis</b><br>2012–2014 enrolment cohort</div>')
    with st.expander("Dataset & methodology"):
        st.write(quality)
        st.caption("Age uses 2014. Tenure ends at the final enrolment date. Descriptive income uses the cleaned cohort median.")
        k=st.selectbox("Customer clusters",["Automatic",2,3,4,5,6],key="cluster_setting")
d,diag,pca=st.cache_data(segment)(data,None if k=="Automatic" else k)
ids=list(pages)
header(["Campaign analysis","Segment economics","Customer modelling","Scenario planning"][ids.index(state.page)],state.page,pages[state.page][1])
if state.page==ids[0]: overview.render(d)
elif state.page==ids[1]: workspaces.roi(d,diag,pca)
elif state.page==ids[2]: workspaces.predictor(d)
else: workspaces.simulator(d)
