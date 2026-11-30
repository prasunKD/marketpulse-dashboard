from pathlib import Path
import csv
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

SOURCE = Path(__file__).with_name("marketing_campaign.csv")
PRODUCT = dict(zip(["MntWines","MntFruits","MntMeatProducts","MntFishProducts","MntSweetProducts","MntGoldProds"], ["Wine","Fruit","Meat","Fish","Sweets","Gold"]))
CHANNEL = {"NumWebPurchases":"Web","NumCatalogPurchases":"Catalogue","NumStorePurchases":"Store"}
PREV = [f"AcceptedCmp{i}" for i in range(1,6)]
CAMPAIGN = dict(zip(PREV + ["Response"], [f"Campaign {i}" for i in range(1,6)] + ["Latest campaign"]))
CAT = ["Education","Marital_Status"]
NUM = ["Age","Income","Kidhome","Teenhome",*PRODUCT,*CHANNEL,"NumDealsPurchases","Recency","NumWebVisitsMonth",*PREV]
FEATURES = NUM + CAT
GROUP = ["Income","Total_Spending","Total_Purchases","Recency","Children","NumDealsPurchases","Age"]

def load_data(path=SOURCE):
    with Path(path).open(encoding="utf-8-sig") as f:
        sep = csv.Sniffer().sniff(f.readline(), delimiters="\t,;").delimiter
    raw = pd.read_csv(path, sep=sep)
    required = (set(FEATURES) - {"Age"}) | {"Year_Birth","ID","Dt_Customer","Response","Z_CostContact","Z_Revenue"}
    if missing := required.difference(raw.columns):
        raise ValueError(f"Missing fields: {sorted(missing)}")
    old = raw.Year_Birth.lt(1900)
    high = raw.Income.gt(600000)
    d = raw.loc[~(old | high)].copy()
    d["Income_missing"] = d.Income.isna()
    d["Income"] = d.Income.fillna(d.Income.median())
    d["Dt_Customer"] = pd.to_datetime(d.Dt_Customer, format="%d-%m-%Y")
    ref = d.Dt_Customer.max()
    d["Age"] = ref.year - d.Year_Birth
    d["Tenure_days"] = (ref - d.Dt_Customer).dt.days
    d["Total_Spending"] = d[list(PRODUCT)].sum(axis=1)
    d["Total_Purchases"] = d[list(CHANNEL)].sum(axis=1)
    d["Children"] = d.Kidhome + d.Teenhome
    d["Has_Children"] = d.Children.gt(0)
    d["Household"] = d.Children.clip(upper=2).map({0:"No children",1:"One child",2:"Two or more"})
    d["Prior_acceptances"] = d[PREV].sum(axis=1)
    d["Age_band"] = pd.cut(d.Age,[0,34,49,64,np.inf],labels=["Under 35","35–49","50–64","65+"])
    d["Income_band"] = pd.cut(d.Income,[-np.inf,25000,50000,75000,np.inf],labels=["≤25k","25–50k","50–75k",">75k"])
    return d, {"Source rows":len(raw),"Cleaned rows":len(d),"Birth year before 1900":int(old.sum()),"Income above 600,000":int(high.sum()),"Income values imputed":int(d.Income_missing.sum()),"Duplicate rows":int(raw.duplicated().sum())}

def segment(d, k=None):
    x = StandardScaler().fit_transform(d[GROUP])
    models, rows = {}, []
    with threadpool_limits(limits=1):
        for n in range(2,7):
            m = KMeans(n_clusters=n,n_init=10,random_state=42).fit(x)
            models[n] = m
            rows.append((n,m.inertia_,silhouette_score(x,m.labels_,sample_size=min(1000,len(d)),random_state=42),np.bincount(m.labels_).min()))
        diag = pd.DataFrame(rows, columns=["Clusters","Inertia","Silhouette","Smallest group"])
        chosen = k or int(diag.loc[diag.Silhouette.idxmax(),"Clusters"])
        model = models[chosen]
        pca = PCA(n_components=2).fit(x)
        coords = pca.transform(x)
    profiles = d.groupby(model.labels_)[GROUP].mean().sort_values("Total_Spending")
    names = {}
    for rank,(i,row) in enumerate(profiles.iterrows(),1):
        family = "families" if row.Children >= 1 else "households"
        tier = "Light-spending" if rank==1 else "High-spending" if rank==chosen else f"Mid-tier {rank-1}"
        names[i] = f"{tier} {family}"
    result = d.assign(Segment=pd.Series(model.labels_,index=d.index).map(names), PC1=coords[:,0], PC2=coords[:,1])
    return result, diag, pca

def train(d):
    x = d[FEATURES].copy()
    x.loc[d.Income_missing,"Income"] = np.nan
    train_x,test_x,train_y,test_y = train_test_split(x,d.Response,test_size=.25,stratify=d.Response,random_state=42)
    prep = ColumnTransformer([("numeric",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),NUM),("category",OneHotEncoder(handle_unknown="ignore"),CAT)],verbose_feature_names_out=False)
    pipe = make_pipeline(prep,LogisticRegression(max_iter=1500,random_state=42)).fit(train_x,train_y)
    return pipe,test_y,pipe.predict_proba(test_x)[:,1]

def predict(pipe, profile):
    if set(FEATURES).difference(profile.keys()) or any(not np.isfinite(profile[c]) or profile[c]<0 for c in NUM) or any(profile[c] not in (0,1) for c in PREV):
        raise ValueError("Supply a complete profile with valid numeric values.")
    sample = pd.DataFrame([profile])[FEATURES]
    prep,model = pipe.steps[0][1],pipe.steps[1][1]
    terms = pd.Series(np.asarray(prep.transform(sample)).ravel()*model.coef_[0],index=prep.get_feature_names_out())
    return pipe.predict_proba(sample)[0,1],terms

def ledger(d, cost, revenue):
    groups = d.groupby("Segment",observed=True)
    records = []
    for name,group in groups:
        for col,label in CAMPAIGN.items():
            n,hits = len(group),int(group[col].sum())
            records.append([name,label,n,hits,hits/n,n*cost,hits*revenue])
    out = pd.DataFrame(records,columns=["Segment","Campaign","Contacts","Conversions","Rate","Cost","Revenue"])
    out["Profit"] = out.Revenue-out.Cost
    out["ROI (%)"] = 100*out.Profit/out.Cost.replace(0,np.nan)
    return out

def simulate(book,budget,cost,revenue,segments,campaigns,optimal=False):
    for shares in [segments,campaigns]:
        if min(shares.values(),default=0)<0 or sum(shares.values())>1.00000001:
            raise ValueError("Allocation must be between zero and 100%.")
    if min(budget,cost,revenue)<0:
        raise ValueError("Financial inputs must be nonnegative.")
    out = book[["Segment","Campaign","Contacts","Rate"]].rename(columns={"Contacts":"Capacity"}).copy()
    out["Allocated"] = 0.
    out["Contacts"] = 0
    for campaign,group in out.groupby("Campaign"):
        limit = budget*campaigns.get(campaign,0)
        for idx,row in group.sort_values("Rate",ascending=False).iterrows():
            if optimal:
                amount = min(limit,cost*row.Capacity) if row.Rate*revenue>cost else 0
            else:
                amount = limit*segments.get(row.Segment,0)
            n = min(int((amount+1e-9)//cost),int(row.Capacity)) if cost else 0
            out.at[idx,"Allocated"] = n*cost if optimal else amount
            out.at[idx,"Contacts"] = n
            if optimal:
                limit = max(0,limit-n*cost)
    out["Cost"] = out.Contacts*cost
    out["Conversions"] = out.Contacts*out.Rate
    out["Revenue"] = out.Conversions*revenue
    out["Profit"] = out.Revenue-out.Cost
    return out
