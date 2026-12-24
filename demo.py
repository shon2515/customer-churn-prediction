"""Original fictional telecom data. No real customer data."""
import numpy as np
import pandas as pd

def demo_data(n=1400, seed=42):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[.55,.25,.20])
    internet = rng.choice(["DSL","Fiber optic","No"], n, p=[.4,.45,.15])
    tech = np.where(internet=="No","No internet service",rng.choice(["Yes","No"],n))
    paperless = rng.choice(["Yes","No"],n)
    monthly = np.round(np.clip(25 + 33*(internet=="Fiber optic") + 17*(internet=="DSL") + 12*(tech=="Yes") + rng.normal(0,8,n),12,110),2)
    total = np.round(monthly*tenure,2)
    score = -1.25 + 1.35*(contract=="Month-to-month") + .60*(internet=="Fiber optic") + .40*(tech=="No") - .035*tenure + .012*(monthly-50) + .2*(paperless=="Yes")
    churn = rng.random(n) < 1/(1+np.exp(-score))
    df = pd.DataFrame({"customerID":[f"DEMO-{i+1:05}" for i in range(n)],
                      "tenure":tenure,"MonthlyCharges":monthly,"TotalCharges":total,
                      "Contract":contract,"InternetService":internet,"TechSupport":tech,
                      "PaperlessBilling":paperless,"Churn":np.where(churn,"Yes","No")})
    df.loc[rng.choice(n,max(1,n//100),replace=False),"TotalCharges"]=np.nan
    return df
