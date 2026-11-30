import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn import metrics as sk
from analytics import CAMPAIGN,PREV,PRODUCT,CHANNEL,CAT,NUM,FEATURES,GROUP,ledger,simulate,train,predict
from ui import chart,heading,html,metrics,bars,download,RUST,TEAL,COLORS

def assumptions(d,prefix):
    a,b=st.columns(2)
    cost=a.number_input("Cost per contact ($)",0.,value=float(d.Z_CostContact.median()),step=.25,key=prefix+"cost")
    revenue=b.number_input("Revenue per conversion ($)",0.,value=float(d.Z_Revenue.median()),step=1.,key=prefix+"revenue")
    st.caption("The source records $3 per contact and $11 per conversion throughout. These editable assumptions estimate historical returns. Each eligible customer counts as one contact per campaign.")
    return cost,revenue

def roi(d,diag,pca):
    cost,revenue=assumptions(d,"roi_")
    book=ledger(d,cost,revenue)
    heading("Return across campaigns","Estimated return on contact cost, by audience and offer.")
    piv=lambda col: book.pivot(index="Segment",columns="Campaign",values=col)[list(CAMPAIGN.values())]
    values=piv("ROI (%)")
    if cost:
        limit=max(1,np.abs(values.to_numpy()).max())
        details=np.stack([piv(col) for col in ["Contacts","Conversions","Rate","Cost","Revenue","Profit"]],axis=-1)
        fig=go.Figure(go.Heatmap(z=values,x=values.columns,y=values.index,customdata=details,zmin=-limit,zmax=limit,colorscale=[[0,"#c77967"],[.5,"#f6f2e7"],[1,"#47847b"]],texttemplate="%{z:.0f}%",colorbar_title="ROI %",hovertemplate="%{y} · %{x}<br>Contacts %{customdata[0]:,.0f} · Conversions %{customdata[1]:,.0f}<br>Rate %{customdata[2]:.1%}<br>Cost $%{customdata[3]:,.0f} · Revenue $%{customdata[4]:,.0f}<br>Profit $%{customdata[5]:,.0f} · ROI %{z:.1f}%<extra></extra>"))
        chart(fig,245+14*len(values))
    else: st.info("ROI is undefined at zero contact cost. Revenue and profit remain available below.")
    a,b=st.columns(2)
    seg=a.selectbox("Segment",sorted(d.Segment.unique()),key="roi_seg")
    camp=b.selectbox("Campaign",list(CAMPAIGN.values()),index=5,key="roi_camp")
    row=book[(book.Segment==seg)&(book.Campaign==camp)].iloc[0]
    cohort=d[d.Segment==seg]
    metrics([("Contacts",f"{row.Contacts:,}","Eligible customers"),("Conversions",f"{row.Conversions:,}",f"{row.Rate:.1%} acceptance"),("Est. profit",f"${row.Profit:,.0f}",camp),("ROI",f"{row['ROI (%)']:.1f}%" if cost else "Undefined","On contact cost")])
    st.caption(f"{seg} · mean age {cohort.Age.mean():.0f} · mean income ${cohort.Income.mean():,.0f} · mean spending ${cohort.Total_Spending.mean():,.0f} · {cohort.Has_Children.mean():.0%} live with children.")
    a,b=st.columns(2)
    with a: heading("Product preferences"); bars(cohort[list(PRODUCT)].mean().rename(PRODUCT),"Average spending ($)")
    with b: heading("Channel preferences"); bars(cohort[list(CHANNEL)].mean().rename(CHANNEL),"Average purchases")
    download("Download segment ledger",book,"segment-roi.csv")
    with st.expander("Segment profiles & clustering diagnostics"):
        st.table(d.groupby("Segment")[GROUP].mean().round(1).assign(Customers=d.Segment.value_counts()))
        st.caption("Standardised K-Means compares 2–6 clusters. Automatic selection uses the highest sampled silhouette. All campaign responses are excluded.")
        st.dataframe(diag,hide_index=True)
        chart(px.line(diag,x="Clusters",y="Inertia",markers=True))
        chart(px.scatter(d,x="PC1",y="PC2",color="Segment",hover_data=["ID"],opacity=.55))
        st.caption("Variance explained by PC1 and PC2: "+", ".join(f"{v:.1%}" for v in pca.explained_variance_ratio_))
        st.table(pd.DataFrame(pca.components_.T,index=GROUP,columns=["PC1 weight","PC2 weight"]).round(3))

def predictor(d):
    model,y,scores=st.cache_resource(train)(d)
    state=st.session_state
    labels={**PRODUCT,**CHANNEL,**CAMPAIGN,"Marital_Status":"Marital status","Kidhome":"Children at home","Teenhome":"Teenagers at home","Recency":"Days since purchase","NumWebVisitsMonth":"Monthly web visits","NumDealsPurchases":"Deal purchases"}
    default={col:int(d[col].median()) for col in NUM}
    default.update({col:d[col].mode()[0] for col in CAT})
    def fill(profile):
        for col in FEATURES: state["prof_"+col]=int(profile[col]) if col in NUM else profile[col]
        state["prediction_profile"]={col:state["prof_"+col] for col in FEATURES}
    if "prediction_profile" not in state: fill(default)
    a,b=st.columns([1.2,1])
    with a:
        heading("Customer profile")
        cid=st.selectbox("Example customer",d.ID,key="prof_id")
        x,z=st.columns(2)
        x.button("Load example customer",on_click=fill,args=(d[d.ID==cid].iloc[0].to_dict(),))
        z.button("Reset profile",on_click=fill,args=(default,))
        with st.form("profile_form"):
            for title,fields in [("Demographics",["Age","Income",*CAT,"Kidhome","Teenhome"]),("Purchasing behaviour",[*PRODUCT,*CHANNEL,"NumDealsPurchases"]),("Engagement",["Recency","NumWebVisitsMonth",*PREV])]:
                with st.expander(title,expanded=title=="Demographics"):
                    cols=st.columns(2)
                    for i,col in enumerate(fields):
                        panel=cols[i%2]
                        label=labels.get(col,col)
                        if col in CAT: panel.selectbox(label,sorted(d[col].unique()),key="prof_"+col)
                        elif col in PREV: panel.selectbox(label,[0,1],format_func=lambda x:"Accepted" if x else "Declined",key="prof_"+col)
                        else: panel.number_input(label,min_value=0,step=1,key="prof_"+col)
            if st.form_submit_button("Predict response",type="primary"):
                state.prediction_profile={col:state["prof_"+col] for col in FEATURES}
    with b:
        heading("Latest offer prediction","Based on the last submitted customer profile.")
        threshold=st.slider("Classification threshold",.01,.99,.5,.01,key="prof_threshold")
        p,terms=predict(model,state.prediction_profile)
        result="Predicted acceptance" if p>=threshold else "Predicted decline"
        html(f'<div class="result"><div class="tiny">Acceptance probability</div><strong>{p:.1%}</strong><br>{result}</div>')
        st.progress(float(p))
        st.caption("Marketing heuristic · "+("Consider a targeted offer and validate the expected margin." if p>=threshold else "Consider a lower-cost channel and evaluate its return."))
        heading("What shaped this estimate?","Largest signed contributions to this profile’s log-odds.")
        largest=terms.loc[terms.abs().nlargest(5).index].sort_values()
        bars(largest,"Log-odds contribution")
    with st.expander("Held-out model performance"):
        pred=scores>=threshold
        vals=[sk.accuracy_score(y,pred),sk.precision_score(y,pred,zero_division=0),sk.recall_score(y,pred,zero_division=0),sk.f1_score(y,pred,zero_division=0),sk.roc_auc_score(y,scores),sk.average_precision_score(y,scores)]
        st.table(pd.DataFrame([vals],columns=["Accuracy","Precision","Recall","F1","ROC AUC","Average precision"]).round(3))
        st.caption(f"{len(y)} held-out customers · {int(y.sum())} accepted · stratified 75/25 split · seed 42. Predictors assume purchasing and engagement records precede the latest offer. The CSV provides no event timestamps to verify this.")
        chart(px.imshow(sk.confusion_matrix(y,pred),x=["Decline","Accept"],y=["Decline","Accept"],labels=dict(x="Predicted",y="Observed"),text_auto=True,color_continuous_scale=["#f5f1df",TEAL]),235)
        fpr,tpr,_=sk.roc_curve(y,scores)
        precision,recall,_=sk.precision_recall_curve(y,scores)
        a,b=st.columns(2)
        with a: heading("ROC curve"); chart(px.line(x=fpr,y=tpr,labels={"x":"False positive rate","y":"True positive rate"}))
        with b: heading("Precision–recall curve"); chart(px.line(x=recall,y=precision,labels={"x":"Recall","y":"Precision"}))
        st.dataframe(pd.DataFrame({"Feature":model.steps[0][1].get_feature_names_out(),"Coefficient":model.steps[1][1].coef_[0]}).sort_values("Coefficient",ascending=False),hide_index=True)

def percent(weights):
    a=np.array(weights,dtype=float)
    if not a.sum(): return [0]*len(a)
    exact=a/a.sum()*100
    vals=np.floor(exact).astype(int)
    vals[np.argsort(vals-exact)[:100-vals.sum()]]+=1
    return vals.tolist()

def simulator(d):
    state=st.session_state
    names=sorted(d.Segment.unique())
    campaigns=list(CAMPAIGN.values())
    def reset():
        for key in list(state):
            if key.startswith("sim_"): del state[key]
    st.button("Reset scenario",on_click=reset,icon=":material/restart_alt:")
    def sync(src,dest): state[dest]=state[src]
    a,b=st.columns([2,1])
    budget=a.slider("Marketing budget ($)",0,100000,5000,key="sim_slider",on_change=sync,args=("sim_slider","sim_budget"))
    b.number_input("Exact budget ($)",0,100000,5000,key="sim_budget",on_change=sync,args=("sim_budget","sim_slider"))
    cost,revenue=assumptions(d,"sim_")
    book=ledger(d,cost,revenue)
    segkeys=["sim_s_"+n for n in names]
    campkeys=["sim_c_"+c for c in campaigns]
    def apply(keys,values):
        for key,v in zip(keys,values): state[key]=int(v)
    if state.get('sim_members')!=names:
        apply(segkeys,percent([1]*len(names)))
        state.sim_members=names
    for keys in [segkeys,campkeys]:
        if any(key not in state for key in keys): apply(keys,percent([1]*len(keys)))
    def clamp(key,keys):
        state[key]=min(state[key],100-sum(state[k] for k in keys if k!=key))
    def sliders(labels,keys):
        for label,key in zip(labels,keys):
            st.slider(label,0,100,format="%d%%",key=key,on_change=clamp,args=(key,keys))
    a,b=st.columns(2)
    with a:
        heading("Segment allocation")
        preset=st.selectbox("Allocation preset",["Equal","Population proportional","Response weighted","Profit optimised"],key="sim_preset")
        pops=d.Segment.value_counts().reindex(names)
        rates=book.pivot(index="Segment",columns="Campaign",values="Rate").loc[names,campaigns]
        campaign_weights={name:state[k]/100 for name,k in zip(campaigns,campkeys)}
        weights=rates.to_numpy()@np.array(list(campaign_weights.values()))
        if st.button("Apply preset"):
            state.sim_opt=preset=="Profit optimised"
            if not state.sim_opt:
                vector={"Equal":np.ones(len(names)),"Population proportional":pops,"Response weighted":weights}[preset]
                apply(segkeys,percent(vector))
        if state.get("sim_opt",False):
            st.caption("Profit optimisation directs each campaign’s funds to the highest positive margin until capacity is reached.")
            if st.button("Edit segment shares"): state.sim_opt=False; st.rerun()
        else: sliders(names,segkeys)
    with b:
        heading("Campaign allocation")
        with st.expander("Edit campaign shares",expanded=True): sliders(campaigns,campkeys)
    segments={name:state[k]/100 for name,k in zip(names,segkeys)}
    equal={n:1/len(names) for n in names}
    baseline=simulate(book,budget,cost,revenue,equal,{c:1/6 for c in campaigns})
    opt=simulate(book,budget,cost,revenue,segments,campaign_weights,True)
    user=opt if state.get("sim_opt",False) else simulate(book,budget,cost,revenue,segments,campaign_weights)
    def summary(frame):
        t=frame.select_dtypes("number").sum()
        return {"Allocated":t.Allocated,"Unallocated":max(0,budget-t.Allocated),"Cost":t.Cost,"Allocated but unspent":max(0,t.Allocated-t.Cost),"Contacts":int(t.Contacts),"Conversions":t.Conversions,"Revenue":t.Revenue,"Profit":t.Profit,"ROI (%)":100*t.Profit/t.Cost if t.Cost else np.nan}
    sums=summary(user)
    metrics([("Expected profit",f"${sums['Profit']:,.0f}","Revenue less cost"),("Conversions",f"{sums['Conversions']:,.1f}","Expected responses"),("Contacts",f"{sums['Contacts']:,}","Whole contacts"),("Remaining",f"${budget-sums['Cost']:,.0f}","Total unspent")])
    st.caption("Segment and campaign shares multiply to form cell budgets. Contacts are rounded down and capped at one per customer per campaign. Repeat contacts across campaigns are allowed. Zero contact cost pauses delivery.")
    comparison=pd.DataFrame([summary(z) for z in [baseline,user,opt]],index=["Equal baseline","Your scenario","Optimised"])
    heading("Scenario comparison")
    st.dataframe(comparison.round(2))
    a,b=st.columns(2)
    with a: bars(comparison.Profit,"Expected profit ($)")
    with b: bars(comparison["ROI (%)"],"Expected ROI (%)")
    byseg=user.groupby("Segment")[["Allocated","Cost","Conversions","Contacts"]].sum()
    byseg["Population"]=pops
    byseg["Historical rate at campaign mix"]=weights/max(sum(campaign_weights.values()),1e-12)
    st.dataframe(byseg.round(3))
    a,b=st.columns(2)
    with a:
        heading("Budget distribution")
        share=byseg.Allocated.copy()
        share["Unallocated"]=max(0,budget-share.sum())
        if share.sum(): chart(px.pie(names=share.index,values=share,hole=.65,color_discrete_sequence=COLORS))
    with b: heading("Expected conversions"); bars(byseg.Conversions,"Conversions")
    heading("Segment × campaign allocation","Allocated dollars before contact rounding and capacity limits.")
    chart(px.imshow(user.pivot(index="Segment",columns="Campaign",values="Allocated")[campaigns],text_auto=".0f",aspect="auto",color_continuous_scale=["#f5f1df",TEAL]),230)
    download("Download scenario",user,"budget-scenario.csv")
