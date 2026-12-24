import hashlib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from demo import demo_data
from ml import (clean_frame, read_table, profile, labels, guess_target, guess_positive,
                default_excludes, clean_name, fit, predict, coerce)
from reporting import excel_report, safe_csv

st.set_page_config(page_title="Smart Customer Churn Prediction",page_icon="📊",layout="wide")
st.title("Smart Customer Churn Prediction System")
st.caption("Customer retention analytics · supervised binary classification")
if st.sidebar.button("Clear session"):
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()

source=st.sidebar.radio("Data source",["Fictional telecom demo","Upload training data"])
if source=="Fictional telecom demo":
    raw=demo_data()
    sig="original-demo-42"
    st.sidebar.caption("Fictional, reproducible data. Not a real business.")
else:
    st.sidebar.info("Use anonymized, authorized data only. Avoid uploading private company or customer data to a public demo.")
    if not st.sidebar.checkbox("I have permission to analyze this dataset."):
        st.info("Confirm authorization in the sidebar to continue.")
        st.stop()
    uploaded=st.sidebar.file_uploader("Training CSV or XLSX",type=["csv","xlsx"])
    if uploaded is None:
        st.info("Upload the extracted Kaggle CSV file to begin. ZIP files are not accepted.")
        st.stop()
    try:
        contents=uploaded.getvalue()
        sig=hashlib.sha256(contents).hexdigest()
        raw=read_table(uploaded.name,contents)
    except Exception as e:
        st.error(f"Could not read training data: {e}" if isinstance(e,ValueError) else "Could not read the training file. Check CSV encoding or Excel format.")
        st.stop()

st.sidebar.divider()
target=st.sidebar.selectbox("Target column",raw.columns.tolist(),index=list(raw.columns).index(guess_target(raw.columns)) if guess_target(raw.columns) else 0,key="target_"+sig)
vals=sorted(labels(raw[target]).dropna().unique().tolist())
if len(vals)!=2:
    st.warning("Choose a target with exactly two distinct labels in the sidebar (e.g. Yes and No).")
    st.dataframe(raw.head(100),hide_index=True,width="stretch")
    st.stop()
p=guess_positive(vals)
positive=st.sidebar.selectbox("Positive label (customer left)",vals,index=vals.index(p) if p else 0,key="positive_"+sig+target)
id_options=[None]+[c for c in raw if c!=target]
id_default=next((c for c in id_options[1:] if clean_name(c) in {"customerid","clientnum","clientid","id"}),None)
id_col=st.sidebar.selectbox("Customer identifier (excluded)",id_options,index=id_options.index(id_default),format_func=lambda c:"No ID column" if c is None else c,key="id_"+sig+target)
all_features=[c for c in raw if c not in {target,id_col}]
suggested=[c for c in all_features if c not in default_excludes(raw.columns,target)]
features=st.sidebar.multiselect("Predictor columns",all_features,default=suggested[:40],key=f"features_{sig}_{target}_{id_col}")
st.sidebar.caption("Exclude IDs, protected attributes, target proxies and any variables only known after churn.")
include_xgb=st.sidebar.checkbox("Include optional XGBoost",value=False)
st.sidebar.divider()
page=st.sidebar.radio("Workspace",["Overview","Data Quality","Churn Analysis","Train & Evaluate","Predict","Export"])

config=(sig,target,positive,id_col,tuple(features),include_xgb)
if st.session_state.get("result_config")!=config:
    st.session_state.pop("fit_result",None)
    st.session_state.pop("pred_output",None)
result=st.session_state.get("fit_result")
st.sidebar.caption("Model: "+(result.winner if result is not None else "Not trained"))

y=labels(raw[target])
observed=y.notna()
count=int((y==positive).sum())
rate=count/int(observed.sum()) if observed.any() else 0
def chart(fig):
    fig.update_layout(margin=dict(l=12,r=12,t=15,b=12),height=350)
    st.plotly_chart(fig,width="stretch")

if page=="Overview":
    a,b,c,d=st.columns(4)
    a.metric("Rows",f"{len(raw):,}")
    b.metric("Positive labels",f"{count:,}")
    c.metric("Observed churn share",f"{rate:.1%}")
    d.metric("Predictors selected",len(features))
    st.caption("Observed labels describe the input dataset, not future predictions.")
    left,right=st.columns(2)
    with left:
        st.subheader("Target distribution")
        counts=y.dropna().value_counts().rename_axis("Target").reset_index(name="Rows")
        chart(px.bar(counts,x="Target",y="Rows",color="Target",color_discrete_sequence=["#176B87","#DB8B35"]))
    with right:
        st.subheader("Workflow")
        st.markdown("1. Review data quality and churn relationships.\n2. Verify target and predictor columns.\n3. Train and compare models using cross-validation.\n4. Evaluate the selected model on held-out customers.\n5. Predict new customers and export results.")
    st.subheader("Data preview")
    st.dataframe(raw.head(100),hide_index=True,width="stretch")

elif page=="Data Quality":
    st.header("Data quality")
    a,b,c=st.columns(3)
    a.metric("Missing cells",int(raw.isna().sum().sum()))
    b.metric("Exact duplicate rows",int(raw.duplicated().sum()))
    c.metric("Missing labels",int(y.isna().sum()))
    if id_col is not None:
        repeat=int(raw[id_col].dropna().duplicated().sum())
        st.write(f"Repeated non-missing customer IDs: {repeat:,}")
    quality=profile(raw)
    st.dataframe(quality,hide_index=True,width="stretch")
    miss=quality[quality["Missing"]>0].sort_values("Missing").tail(20)
    if not miss.empty:
        chart(px.bar(miss,x="Missing",y="Column",orientation="h",color_discrete_sequence=["#DB8B35"]))
    st.info("Blank strings become missing cells. Missing targets and exact duplicate input rows are excluded from fitting. Feature values are imputed within training folds.")

elif page=="Churn Analysis":
    st.header("Descriptive churn analysis")
    st.caption("Associations in observed input labels; not causal effects.")
    choices=[c for c in raw if c not in [target,id_col] and 1<raw[c].nunique(dropna=True)<=25]
    if choices:
        group=st.selectbox("Compare by category",choices)
        tmp=pd.DataFrame({"Group":raw[group].astype("string").fillna("(Missing)"),"Positive":y.eq(positive).where(observed)})
        grouped=tmp.dropna(subset=["Positive"]).groupby("Group",as_index=False).agg(Customers=("Positive","size"),Churned=("Positive","sum"))
        grouped["Churn share"]=grouped["Churned"]/grouped["Customers"]
        chart(px.bar(grouped.sort_values("Churn share",ascending=False),x="Group",y="Churn share",hover_data=["Customers","Churned"],color_discrete_sequence=["#176B87"]))
        st.dataframe(grouped,hide_index=True,width="stretch")
    else:
        st.info("No categorical column with 2–25 groups.")
    nums=[c for c in raw if c!=target and c!=id_col and pd.api.types.is_numeric_dtype(raw[c]) and not pd.api.types.is_bool_dtype(raw[c])]
    if nums:
        n=st.selectbox("Numeric feature",nums)
        x=pd.DataFrame({"Feature":pd.to_numeric(raw[n],errors="coerce"),"Target":y}).dropna()
        if not x.empty:
            chart(px.histogram(x,x="Feature",color="Target",barmode="overlay",opacity=.65,
                               labels={"Feature":n},color_discrete_sequence=["#176B87","#DB8B35"]))

elif page=="Train & Evaluate":
    st.header("Train and evaluate")
    st.markdown("**Protocol:** approximately 80/20 grouped stratified split; three-fold grouped cross-validation on training data only. Select the highest mean average precision (AP), then evaluate that model on the held-out test.")
    st.caption("AP summarizes precision–recall performance. Fixed 0.50 prediction threshold; Brier score and reliability plot assess probability quality. No accuracy target is guaranteed.")
    confirmed=st.checkbox("I confirmed one row per customer, the positive label, and predictors available before the churn outcome.",value=(source=="Fictional telecom demo"),key="confirm_"+sig)
    if st.button("Train models",type="primary",disabled=not confirmed or not features):
        st.session_state.pop("fit_result",None)
        st.session_state.pop("pred_output",None)
        result=None
        try:
            with st.spinner("Training and comparing models. This may take a few minutes."):
                result=fit(raw,target,positive,features,include_xgb,id_col)
            st.session_state.fit_result=result
            st.session_state.result_config=config
        except (ValueError,TypeError) as e:
            st.error(f"Training could not be completed: {e}")
        except Exception:
            st.error("Training failed. Check data quality or reduce the feature count/row count.")
    if result is None:
        st.info("Train the selected features to view results.")
    else:
        st.success("Selected model: "+result.winner)
        a,b,c=st.columns(3)
        a.metric("Training rows",f"{result.train_n:,}")
        b.metric("Held-out test rows",f"{result.test_n:,}")
        c.metric("Excluded rows",f"{result.dropped:,}")
        st.subheader("Cross-validation comparison")
        st.dataframe(result.comparison.style.format({c:"{:.3f}" for c in result.comparison.columns if c!="Model"}),hide_index=True,width="stretch")
        chart(px.bar(result.comparison,x="CV PR-AUC (AP)",y="Model",orientation="h",error_x="AP std",color_discrete_sequence=["#176B87"]))
        st.subheader("Held-out evaluation")
        cols=st.columns(4)
        for i,(m,v) in enumerate(result.metrics.items()):
            cols[i%4].metric(m,f"{v:.3f}")
        st.caption("Classification metrics at threshold 0.50; lower Brier score is better. A low/non-predictive model is a legitimate result.")
        left,right=st.columns(2)
        with left:
            st.markdown("**Confusion matrix**")
            chart(px.imshow(result.confusion,x=["Predicted negative","Predicted positive"],y=["Actual negative","Actual positive"],
                            text_auto=True,color_continuous_scale="Blues"))
        with right:
            st.markdown("**ROC curve**")
            fpr,tpr=result.roc
            fig=go.Figure([go.Scatter(x=fpr,y=tpr,mode="lines",name="Selected model"),go.Scatter(x=[0,1],y=[0,1],mode="lines",line=dict(dash="dash"),name="Chance")])
            fig.update_xaxes(title="False positive rate")
            fig.update_yaxes(title="True positive rate")
            chart(fig)
        left,right=st.columns(2)
        with left:
            st.markdown("**Precision–recall curve**")
            precision,recall=result.pr
            fig=go.Figure([go.Scatter(x=recall,y=precision,mode="lines",name="Selected model"),
                           go.Scatter(x=[0,1],y=[result.baseline_rate]*2,mode="lines",line=dict(dash="dash"),name="Prevalence")])
            fig.update_xaxes(title="Recall")
            fig.update_yaxes(title="Precision")
            chart(fig)
        with right:
            st.markdown("**Reliability diagram**")
            fraction,mean=result.calibration
            fig=go.Figure([go.Scatter(x=mean,y=fraction,mode="lines+markers",name="Observed"),
                           go.Scatter(x=[0,1],y=[0,1],mode="lines",line=dict(dash="dash"),name="Ideal")])
            fig.update_xaxes(title="Mean predicted score",range=[0,1])
            fig.update_yaxes(title="Observed positive fraction",range=[0,1])
            chart(fig)
        st.subheader("Permutation importance")
        st.caption("Decrease in held-out AP when a feature is shuffled (three repeats, up to 1,000 rows). Negative values are possible. This measures predictive association, not causality or individual explanations.")
        chart(px.bar(result.importance.head(15).iloc[::-1],x="AP decrease",y="Feature",orientation="h",error_x="Std",color_discrete_sequence=["#176B87"]))
        st.dataframe(result.importance,hide_index=True,width="stretch")

elif page=="Predict":
    st.header("Customer risk prediction")
    if result is None:
        st.info("Train a model first in Train & Evaluate.")
    else:
        st.caption(f"Selected model: {result.winner}. Scores are estimated churn probabilities, not guaranteed calibrated probabilities. Predictions are illustrative until validated in the deployment population.")
        threshold=st.slider("Decision threshold",.05,.95,.5,step=.05)
        band=st.slider("Medium/high risk band boundaries",.0,1.0,(.4,.7),step=.05)
        if band[0]>=band[1]:
            st.warning("Medium boundary must be lower than high boundary.")
            st.stop()
        kind=st.radio("Prediction mode",["Individual","Batch CSV/XLSX"],horizontal=True)
        if kind=="Individual":
            st.caption("Enter values known before the outcome. Suggested defaults are input examples, not recommendations.")
            with st.form("individual"):
                input_values={}
                cols=st.columns(2)
                for i,f in enumerate(result.features):
                    with cols[i%2]:
                        if f in result.numeric:
                            vals=pd.to_numeric(raw[f],errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
                            default=float(vals.median()) if len(vals) else 0.
                            input_values[f]=st.number_input(f,value=default,format="%.4f")
                        else:
                            values=raw[f].dropna().astype(str).unique().tolist()
                            input_values[f]=st.selectbox(f,sorted(values)+["(Missing value)"])
                            if input_values[f]=="(Missing value)":
                                input_values[f]=np.nan
                submit=st.form_submit_button("Predict customer",type="primary")
            if submit:
                try:
                    scores=predict(result,pd.DataFrame([input_values]),threshold,band[1],band[0])
                    st.session_state.pred_output=(config,scores,threshold,band)
                except ValueError as e:
                    st.error(str(e))
        else:
            st.caption("New unlabeled data must contain the same predictor columns; extra columns are ignored. Unknown categories are encoded as unseen values.")
            template=raw[result.features].head(0).to_csv(index=False).encode("utf-8")
            st.download_button("Download input template",template,file_name="customer_prediction_template.csv",mime="text/csv")
            new=st.file_uploader("Prediction CSV or XLSX",type=["csv","xlsx"],key="batch")
            if new and st.button("Predict batch",type="primary"):
                try:
                    table=read_table(new.name,new.getvalue())
                    scores=predict(result,table,threshold,band[1],band[0])
                    st.session_state.pred_output=(config,scores,threshold,band)
                except ValueError as e:
                    st.error(str(e))
                except Exception:
                    st.error("Unable to score these records. Check file format and predictor columns.")
        saved=st.session_state.get("pred_output")
        if saved and saved[0]==config:
            _,scores,last_threshold,last_band=saved
            st.caption(f"Last prediction run: threshold {last_threshold:.2f}; bands {last_band[0]:.2f}/{last_band[1]:.2f}. Re-run prediction to apply changes.")
            a,b,c=st.columns(3)
            a.metric("Customers scored",f"{len(scores):,}")
            b.metric("High risk",f"{int(scores['Risk band'].eq('High').sum()):,}")
            c.metric("Mean score",f"{scores['Churn score'].mean():.1%}")
            if len(scores)==1:
                st.metric("Churn score",f"{scores['Churn score'].iloc[0]:.1%}")
            st.dataframe(scores.sort_values("Churn score",ascending=False),hide_index=True,width="stretch",
                         column_config={"Churn score":st.column_config.NumberColumn(format="percent")})
            risk_counts=scores["Risk band"].value_counts().reindex(["Low","Medium","High"],fill_value=0).rename_axis("Risk").reset_index(name="Customers")
            chart(px.bar(risk_counts,x="Risk",y="Customers",color="Risk",color_discrete_map={"Low":"#16896B","Medium":"#DB8B35","High":"#D64F43"}))
            st.caption("Input row is the 1-based row order of the uploaded file, excluding the header. Risk bands are configurable operational labels, not validated probabilities or causal recommendations.")

else:
    st.header("Export reports")
    if result is None:
        st.info("Train a model before exporting.")
    else:
        saved=st.session_state.get("pred_output")
        scores=None
        if saved and saved[0]==config:
            scores=saved[1].copy()
            scores["Decision threshold"]=saved[2]
            scores["Medium boundary"]=saved[3][0]
            scores["High boundary"]=saved[3][1]
        data=excel_report(result,scores,source=source)
        st.download_button("Download Excel evaluation & predictions",data,file_name="Churn_Analysis_Report.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",type="primary")
        if scores is not None:
            st.download_button("Download prediction CSV",safe_csv(scores),
                               file_name="Churn_Predictions.csv",mime="text/csv")
        st.caption("No original personal customer fields or identifiers are exported. Test metrics and scores are included.")

st.divider()
st.caption("Portfolio prototype · no external AI API · do not use for consequential decisions without independent validation, fairness checks and appropriate safeguards.")
