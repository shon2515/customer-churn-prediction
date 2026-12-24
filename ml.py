"""Small, bounded binary-classification pipeline with a held-out test."""
from dataclasses import dataclass
from io import BytesIO
import re
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import cross_validate
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score, confusion_matrix,
                             roc_curve, precision_recall_curve, brier_score_loss)
from sklearn.calibration import calibration_curve
from threadpoolctl import threadpool_limits

MAX_ROWS=20000
MAX_COLS=80
MAX_CATEGORIES=100
SEED=42
PROTECTED={"gender","sex","race","ethnicity","religion","age","seniorcitizen","customerage","maritalstatus","marital_status","geography","nationality"}
POST={"churn","churnvalue","churnlabel","churnstatus","churnreason","churnscore","customerstatus","exited","attritionflag","attrition_flag","churncategory","satisfactionscore"}
def clean_name(name):
    return re.sub(r"[^a-z0-9]","",str(name).lower())
def default_excludes(columns,target):
    reserved={clean_name(x) for x in PROTECTED|POST}
    out=[]
    for c in columns:
        n=clean_name(c)
        if c==target or n in reserved or n in {"id","customerid","clientid","clientnum","rownumber","surname","name","email","phone","accountnumber","address","ssn"} or n.startswith(("naivebayes","churnreason","churnscore","attritionflag")):
            out.append(c)
    return out

def clean_frame(df):
    df=df.copy()
    df.columns=[str(c).strip() for c in df.columns]
    if len(set(df.columns))!=len(df.columns) or any(not c for c in df.columns):
        raise ValueError("Column names must be unique and nonempty.")
    if len(df.columns)>MAX_COLS or len(df)>MAX_ROWS:
        raise ValueError(f"Limit: {MAX_ROWS:,} rows and {MAX_COLS} columns.")
    for c in df.columns:
        if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]):
            s=df[c].astype("string").str.strip()
            df[c]=s.mask(s.eq(""))
    return df

def read_table(name,data):
    if len(data)>10*1024*1024:
        raise ValueError("File size limit is 10 MB.")
    if name.lower().endswith(".csv"):
        df=pd.read_csv(BytesIO(data),encoding="utf-8-sig",nrows=MAX_ROWS+1)
    elif name.lower().endswith(".xlsx"):
        df=pd.read_excel(BytesIO(data),engine="openpyxl",sheet_name=0,nrows=MAX_ROWS+1)
    else:
        raise ValueError("Use CSV or XLSX (first worksheet).")
    if df.empty:
        raise ValueError("No data rows found.")
    return clean_frame(df)

def profile(df):
    return pd.DataFrame({"Column":df.columns,"Type":df.dtypes.astype(str).tolist(),
                         "Missing":df.isna().sum().to_numpy(),"Unique":df.nunique().to_numpy()})

def labels(s):
    return s.astype("string").str.strip()

def guess_target(cols):
    return next((c for preferred in ["churn","exited","attritionflag","churnlabel","churnvalue"] for c in cols if clean_name(c)==preferred),None)

def guess_positive(values):
    return next((v for p in ["yes","1","1.0","true","attrited customer","churned","churn"] for v in values if str(v).lower()==p),None)

def choose_types(X):
    numeric=[]
    for c in X:
        s=X[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            numeric.append(c)
        elif not pd.api.types.is_bool_dtype(s):
            filled=s.dropna()
            if len(filled) and pd.to_numeric(filled,errors="coerce").notna().mean()>=.98:
                numeric.append(c)
    return numeric,[c for c in X if c not in numeric]

def coerce(X,numeric,categorical):
    Z=pd.DataFrame(index=X.index)
    for c in numeric:
        Z[c]=pd.to_numeric(X[c],errors="coerce").replace([np.inf,-np.inf],np.nan).astype(float)
    for c in categorical:
        s=X[c].astype("string").str.strip().mask(lambda v:v.eq(""))
        Z[c]=s.astype(object).where(s.notna(),np.nan)
    return Z

def make_pipe(numeric,categorical,model):
    transforms=[]
    if numeric:
        transforms.append(("num",Pipeline([("impute",SimpleImputer(strategy="median",keep_empty_features=True)),
                                           ("scale",StandardScaler())]),numeric))
    if categorical:
        transforms.append(("cat",Pipeline([("impute",SimpleImputer(strategy="constant",fill_value="__MISSING__",keep_empty_features=True)),
                                           ("encode",OneHotEncoder(handle_unknown="ignore",min_frequency=3,max_categories=30,sparse_output=False))]),categorical))
    return Pipeline([("preprocess",ColumnTransformer(transforms,remainder="drop")),("model",model)])

def candidates(include_xgb=False):
    result={
        "Dummy baseline":DummyClassifier(strategy="prior"),
        "Logistic Regression":LogisticRegression(max_iter=600,random_state=SEED),
        "Random Forest":RandomForestClassifier(n_estimators=100,min_samples_leaf=4,max_depth=12,random_state=SEED,n_jobs=1),
        "Gradient Boosting":HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,random_state=SEED)}
    if include_xgb:
        try:
            from xgboost import XGBClassifier
        except ImportError as e:
            raise ValueError("Install optional xgboost with: python -m pip install xgboost") from e
        result["XGBoost"]=XGBClassifier(n_estimators=100,max_depth=4,learning_rate=.08,eval_metric="logloss",n_jobs=1,random_state=SEED)
    return result

@dataclass
class Result:
    model: object
    winner: str
    target: str
    positive: str
    negative: str
    features: list
    numeric: list
    categorical: list
    comparison: pd.DataFrame
    metrics: dict
    confusion: np.ndarray
    roc: tuple
    pr: tuple
    calibration: tuple
    importance: pd.DataFrame
    samples: pd.DataFrame
    train_n: int
    test_n: int
    dropped: int
    baseline_rate: float

def fit(df,target,positive,features,include_xgb=False,id_column=None):
    df=clean_frame(df)
    if target not in df or not features or target in features or len(set(features))!=len(features):
        raise ValueError("Select a target and unique non-target features.")
    if any(c not in df for c in features):
        raise ValueError("Missing selected features.")
    if len(features)>40:
        raise ValueError("Select at most 40 features.")
    if id_column is not None:
        if id_column not in df or id_column in features or id_column==target:
            raise ValueError("Customer identifier must not be a predictor or target.")
        ids=df[id_column].dropna().astype(str)
        if ids.duplicated().any():
            raise ValueError("Repeated customer IDs detected. This app requires a single row per customer. Prepare customer-level data first.")
    yraw=labels(df[target])
    # Preserve legitimate identical profiles from different customers. Remove only exact full input rows.
    selected=df.loc[yraw.notna()].drop_duplicates().copy()
    selected[target]=labels(selected[target])
    clean=selected.reset_index(drop=True)
    dropped=len(df)-len(clean)
    available=sorted(clean[target].unique().tolist())
    if len(available)!=2 or positive not in available:
        raise ValueError("Exactly two distinct target labels are required. Choose the churn label.")
    negative=next(v for v in available if v!=positive)
    y=clean[target].eq(positive).astype(int)
    if len(clean)<100 or y.value_counts().min()<20:
        raise ValueError("Need at least 100 usable rows and 20 rows in each target class.")
    Xraw=clean[features]
    # Group identical raw feature vectors before split. Repeat observations could otherwise leak.
    groups=pd.util.hash_pandas_object(Xraw,index=False)
    # Data types inferred using training partition only.
    # Group-aware split ensures repeated feature vectors stay within one partition.
    from sklearn.model_selection import StratifiedGroupKFold
    splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    tri,tei=next(splitter.split(Xraw,y,groups))
    Xtr_raw,Xte_raw=Xraw.iloc[tri],Xraw.iloc[tei]
    ytr,yte=y.iloc[tri],y.iloc[tei]
    gtr=groups.iloc[tri]
    if min(ytr.value_counts().min(),yte.value_counts().min())<3 or ytr.nunique()!=2 or yte.nunique()!=2:
        raise ValueError("Grouped split could not provide both classes. Use a larger, more diverse dataset.")
    numeric,categorical=choose_types(Xtr_raw)
    if any(Xtr_raw[c].nunique(dropna=True)>MAX_CATEGORIES for c in categorical):
        raise ValueError("High-cardinality categorical column detected (>100 unique training values). Exclude identifiers, dates and free text.")
    width=len(numeric)+sum(min(30, Xtr_raw[c].nunique(dropna=True)+1) for c in categorical)
    if width>400:
        raise ValueError("Too many encoded features for the bounded demo (limit 400). Select fewer categorical columns.")
    Xtr=coerce(Xtr_raw,numeric,categorical)
    Xte=coerce(Xte_raw,numeric,categorical)
    cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED)
    splits=list(cv.split(Xtr,ytr,gtr))
    if any(ytr.iloc[a].nunique()!=2 or ytr.iloc[b].nunique()!=2 for a,b in splits):
        raise ValueError("Cross-validation failed to represent both classes; use a larger, more diverse dataset.")
    scores=[]
    pipes={}
    with threadpool_limits(limits=1):
        for name,est in candidates(include_xgb).items():
            pipe=make_pipe(numeric,categorical,est)
            cvres=cross_validate(pipe,Xtr,ytr,cv=splits,scoring={"ap":"average_precision","auc":"roc_auc","f1":"f1","bal_acc":"balanced_accuracy"},n_jobs=1,error_score="raise")
            scores.append({"Model":name,"CV PR-AUC (AP)":float(cvres["test_ap"].mean()),"AP std":float(cvres["test_ap"].std()),
                           "CV ROC-AUC":float(cvres["test_auc"].mean()),"CV F1":float(cvres["test_f1"].mean()),
                           "CV balanced accuracy":float(cvres["test_bal_acc"].mean())})
            pipes[name]=pipe
        comparison=pd.DataFrame(scores).sort_values("CV PR-AUC (AP)",ascending=False,kind="stable").reset_index(drop=True)
        winner=comparison.iloc[0]["Model"]
        model=pipes[winner].fit(Xtr,ytr)
        prob=model.predict_proba(Xte)[:,1]
        pred=(prob>=.5).astype(int)
        metrics={"Accuracy":accuracy_score(yte,pred),"Balanced accuracy":balanced_accuracy_score(yte,pred),
                 "Precision":precision_score(yte,pred,zero_division=0),"Recall":recall_score(yte,pred,zero_division=0),
                 "F1":f1_score(yte,pred,zero_division=0),"ROC-AUC":roc_auc_score(yte,prob),
                 "PR-AUC (AP)":average_precision_score(yte,prob),"Brier score":brier_score_loss(yte,prob)}
        # Held-out permutation importance is descriptive only, not model selection.
        imp=permutation_importance(model,Xte,yte,scoring="average_precision",n_repeats=3,random_state=SEED,n_jobs=1,max_samples=min(1000,len(Xte)))
    importance=pd.DataFrame({"Feature":features,"AP decrease":imp.importances_mean,"Std":imp.importances_std}).sort_values("AP decrease",ascending=False)
    samples=pd.DataFrame({"Actual":yte.to_numpy(),"Predicted at 0.5":pred,"Model score":prob})
    return Result(model,winner,target,positive,negative,list(features),numeric,categorical,comparison,metrics,
                  confusion_matrix(yte,pred,labels=[0,1]),roc_curve(yte,prob)[:2],precision_recall_curve(yte,prob)[:2],
                  calibration_curve(yte,prob,n_bins=8,strategy="quantile"),importance,samples,len(Xtr),len(Xte),dropped,float(yte.mean()))

def predict(result,df,threshold=.5,high=.7,medium=.4):
    df=clean_frame(df)
    missing=[c for c in result.features if c not in df]
    if missing:
        raise ValueError("Missing required feature columns: "+", ".join(missing))
    if df.empty:
        raise ValueError("No prediction rows.")
    if not 0<=medium<high<=1 or not 0<=threshold<=1:
        raise ValueError("Invalid threshold or risk bands.")
    X=coerce(df[result.features],result.numeric,result.categorical)
    if X.isna().all(axis=1).any():
        raise ValueError("At least one record has no usable feature values.")
    score=result.model.predict_proba(X)[:,1]
    out=pd.DataFrame({"Input row":range(1,len(df)+1),"Churn score":score,
                      "Predicted label":np.where(score>=threshold,result.positive,result.negative),
                      "Risk band":np.where(score>=high,"High",np.where(score>=medium,"Medium","Low"))})
    return out
