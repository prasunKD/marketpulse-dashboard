import numpy as np
import pytest
from streamlit.testing.v1 import AppTest
from analytics import load_data,segment,train,predict,simulate,ledger,FEATURES,PRODUCT,CHANNEL,CAMPAIGN

@pytest.fixture(scope="module")
def dataset():
    return load_data()[0]

def test_cleaning(dataset):
    d,q=load_data()
    assert (len(d),q["Source rows"],q["Income values imputed"])==(2237,2240,24)
    assert d.Income.notna().all() and d.Year_Birth.min()==1900
    assert (d.Total_Spending==d[list(PRODUCT)].sum(axis=1)).all()
    assert (d.Total_Purchases==d[list(CHANNEL)].sum(axis=1)).all()
    assert (d.Age==2014-d.Year_Birth).all()
    assert d.Response.sum()==334

def test_segments(dataset):
    a,diag,_=segment(dataset)
    b,_,_=segment(dataset)
    assert a.Segment.nunique()==diag.loc[diag.Silhouette.idxmax(),"Clusters"]
    assert a.Segment.equals(b.Segment)

def test_roi_and_simulation(dataset):
    d=dataset.assign(Segment="Single segment")
    book=ledger(d,3,11)
    latest=book.iloc[-1]
    assert latest["ROI (%)"]==pytest.approx(100*(334*11-len(d)*3)/(len(d)*3))
    assert ledger(d,0,11)["ROI (%)"].isna().all()
    assert ledger(d.iloc[:0],3,11).empty
    seg={"Single segment":1}
    camp={"Latest campaign":1}
    for budget,cost in [(100000,3),(0,3),(25,0),(28,3)]:
        result=simulate(book,budget,cost,11,seg,camp)
        assert result.Cost.sum()<=budget and (result.Contacts<=result.Capacity).all()
        assert result.Contacts.sum()==(min(len(d),int(budget//cost)) if cost else 0)
        assert np.allclose(result.Profit,result.Conversions*11-result.Cost)
    with pytest.raises(ValueError): simulate(book,250,3,11,seg,{"Latest campaign":1.1})
    for revenue in [0,11,100]:
        best=simulate(book,250,3,revenue,seg,camp,True)
        assert best.Cost.sum()<=250 and best.Profit.sum()>=0
        assert best.Profit.sum()>=simulate(book,250,3,revenue,seg,camp).Profit.sum()

def test_response(dataset):
    model,y,scores=train(dataset)
    example=dataset.iloc[0][FEATURES].to_dict()
    p,terms=predict(model,example)
    assert 0<=p<=1 and len(y)==560
    assert p==pytest.approx(1/(1+np.exp(-(terms.sum()+model.steps[1][1].intercept_[0]))))
    with pytest.raises(ValueError): predict(model,{})
    with pytest.raises(ValueError): predict(model,dict(example,Income=-1))

def test_workspace_navigation():
    app=AppTest.from_file("../app.py",default_timeout=60).run()
    assert not app.exception
    app.radio(key="view_section").set_value("Audience analysis").run()
    assert not app.exception
    app.radio(key="view_section").set_value("Customer explorer").run()
    assert not app.exception
    for key in ["grid_view","tune","account_balance_wallet"]:
        app.button(key="nav_"+key).click().run()
        assert not app.exception
    app.number_input(key="sim_budget").set_value(2500).run()
    assert app.slider(key="sim_slider").value==2500
    assert not app.exception
