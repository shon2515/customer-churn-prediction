from io import BytesIO
import pandas as pd

def excel_report(result,predictions=None,source='Unspecified'):
    buf=BytesIO()
    info=pd.DataFrame({"Setting":["Source","Selected model","Target","Positive label","Training rows","Test rows","Dropped rows","Threshold"],
                       "Value":[source,result.winner,result.target,result.positive,result.train_n,result.test_n,result.dropped,.5]})
    sheets={"Run information":info,"CV comparison":result.comparison,
            "Held-out metrics":pd.DataFrame(list(result.metrics.items()),columns=["Metric","Value"]),
            "Feature importance":result.importance,"Test predictions":result.samples,
            "Confusion matrix":pd.DataFrame(result.confusion,index=["Actual negative","Actual positive"],columns=["Predicted negative","Predicted positive"]).reset_index(names="Class")}
    if predictions is not None:
        sheets["New predictions"]=predictions
    with pd.ExcelWriter(buf,engine="xlsxwriter",engine_kwargs={"options":{"strings_to_formulas":False,"strings_to_urls":False}}) as writer:
        for name,table in sheets.items():
            table.to_excel(writer,sheet_name=name,index=False)
            ws=writer.sheets[name]
            ws.freeze_panes(1,0)
            if len(table.columns):
                ws.autofilter(0,0,len(table),len(table.columns)-1)
                ws.set_column(0,len(table.columns)-1,23)
    return buf.getvalue()


def safe_csv(frame):
    frame=frame.copy()
    for c in frame.columns:
        if pd.api.types.is_object_dtype(frame[c]) or pd.api.types.is_string_dtype(frame[c]):
            frame[c]=frame[c].map(lambda v: "\x27"+v if isinstance(v,str) and v.lstrip().startswith(("=","+","-","@")) else v)
    return frame.to_csv(index=False).encode("utf-8-sig")
