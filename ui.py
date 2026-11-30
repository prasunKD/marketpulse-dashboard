from html import escape
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

INK, RUST, TEAL, PALE = "#173842","#b2492d","#347c79","#b5c9c4"
COLORS = [TEAL,RUST,"#667b9d","#927646","#726984","#5c7560"]
px.defaults.color_discrete_sequence = COLORS

def html(source):
    st.markdown(source,unsafe_allow_html=True)

def header(section,title,description):
    html(f'<div class="folio">MARKETPULSE <span>/</span> {escape(section.upper())}</div><h1 class="title">{escape(title)}</h1><p class="deck">{escape(description)}</p>')

def heading(title,sub=""):
    html(f'<h3 class="section-title">{escape(title)}</h3>' + (f'<div class="sub">{escape(sub)}</div>' if sub else ""))

def metrics(items):
    html('<div class="metrics">' + ''.join(f'<div><small>{escape(label)}</small><b>{escape(str(value))}</b><em>{escape(note)}</em></div>' for label,value,note in items) + '</div>')

def chart(fig,h=310):
    fig.update_layout(height=h,template="simple_white",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font=dict(family="Arial",size=12,color=INK),margin=dict(t=18,b=12,l=8,r=18),legend=dict(orientation="h",y=-.24,title_text=""),hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(showline=False,showgrid=False,automargin=True)
    fig.update_yaxes(showline=False,gridcolor="#e1e3dc",automargin=True)
    st.plotly_chart(fig,width="stretch",theme=None,config={"displayModeBar":False,"responsive":True})

def bars(series,xlabel):
    series=series.sort_values()
    chart(go.Figure(go.Bar(x=series.values,y=series.index,orientation="h",marker_color=TEAL)).update_xaxes(title=xlabel))

def download(label,data,file):
    st.download_button(label,data.to_csv(index=False).encode("utf-8-sig"),file,"text/csv",icon=":material/download:")
