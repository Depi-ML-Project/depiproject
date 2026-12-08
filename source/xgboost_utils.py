"""Shared XGBoost inputs and saved reports. Run its notebook to train."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from source.paths import MODELS, ML_REPORTS, COMMON_COMPARISON
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, f1_score, recall_score, confusion_matrix, classification_report

NUMERIC = ["open", "high", "low", "close", "volume", "return", "ma_20", "ma_50", "volatility_20", "rsi_14", "volume_change", "intraday_return", "price_range", "ma20_distance", "ma50_distance"]
FEATURES = NUMERIC + ["sector", "symbol"]

def add_xgboost_inputs(frame):
    """Use the same four formulas in the notebook and the dashboard."""
    out = frame.copy()
    out["intraday_return"] = (out["close"] - out["open"]) / out["open"]
    out["price_range"] = (out["high"] - out["low"]) / out["open"]
    out["ma20_distance"] = (out["close"] - out["ma_20"]) / out["ma_20"]
    out["ma50_distance"] = (out["close"] - out["ma_50"]) / out["ma_50"]
    return out

def date_folds(X, info, n_splits=3):
    """Keep whole dates together and remove labels crossing each boundary."""
    dates = np.sort(info.loc[X.index, "date"].unique())
    blocks = np.array_split(dates, n_splits + 1)
    folds=[]
    rows=info.loc[X.index]
    for i in range(1, n_splits + 1):
        end=pd.Timestamp(blocks[i-1][-1]); start=pd.Timestamp(blocks[i][0]); stop=pd.Timestamp(blocks[i][-1])
        train=(rows.date <= end) & (rows.next_date <= end)
        val=rows.date.between(start, stop) & (rows.next_date <= stop)
        tr=np.flatnonzero(train.to_numpy()); va=np.flatnonzero(val.to_numpy())
        assert rows.iloc[tr].next_date.max() < rows.iloc[va].date.min()
        folds.append((tr,va))
    return folds

def scores(y, pred, proba):
    return {"test_accuracy":float(accuracy_score(y,pred)), "test_balanced_acc":float(balanced_accuracy_score(y,pred)), "test_roc_auc":float(roc_auc_score(y,proba)), "test_f1":float(f1_score(y,pred,zero_division=0)), "recall_down":float(recall_score(y,pred,pos_label=0,zero_division=0)), "recall_up":float(recall_score(y,pred,pos_label=1,zero_division=0))}

def save_results(root, model, model_df, X_test, y_test, search, split_info):
    root=Path(root); report=root/ML_REPORTS/"xgboost"; report.mkdir(parents=True,exist_ok=True)
    (root/MODELS).mkdir(parents=True,exist_ok=True)
    joblib.dump({"model":model,"features":FEATURES,"training_end":str(sorted(model_df.date.unique())[int(model_df.date.nunique() * 0.70)-1]),"experiment":"Original 17-input XGBoost experiment"},root/MODELS/"xgboost.joblib")
    prob=model.predict_proba(X_test)[:,1]; pred=model.predict(X_test)
    result=scores(y_test,pred,prob)
    result.update({"model":"XGBoost","rows":len(y_test),"test_start":str(split_info.loc[X_test.index,'date'].min().date()),"test_end":str(split_info.loc[X_test.index,'date'].max().date()),"cv_roc_auc":float(search.best_score_),"best_params":search.best_params_,"confusion_matrix":confusion_matrix(y_test,pred).tolist(),"classification_report":classification_report(y_test,pred,output_dict=True,zero_division=0),"input_count":17,"includes_benchmark":True,"note":"Supplied features; original 70/15/15 date split. Final labels and split-crossing labels removed. Date-based CV replaces the original symbol-ordered row CV. Test period was already inspected in the supplied notebook."})
    (report/'metrics.json').write_text(json.dumps(result,indent=2,default=lambda x:x.item()),encoding='utf-8')
    pd.DataFrame(search.cv_results_).to_csv(report/'search_results.csv',index=False)
    # Fair comparison: same stock rows, dates and known labels for every saved model.
    common=add_xgboost_inputs(model_df.loc[X_test.index]).query("symbol != '^GSPC'").copy()
    common['close_vs_ma20']=common.close/common.ma_20-1
    common['close_vs_ma50']=common.close/common.ma_50-1
    common['ma20_vs_ma50']=common.ma_20/common.ma_50-1
    bundles={}
    for name,filename in [('Logistic Regression','logistic_regression.joblib'),('Random Forest','random_forest.joblib'),('XGBoost','xgboost.joblib')]:
        obj=joblib.load(root/MODELS/filename)
        if isinstance(obj,dict):
            est=next(obj[k] for k in ['model','pipeline','estimator'] if k in obj)
            cols=obj.get('features',obj.get('feature_cols',list(est.feature_names_in_)))
        else: est=obj; cols=list(est.feature_names_in_)
        bundles[name]=(est,cols)
    valid=np.ones(len(common),dtype=bool)
    for est,cols in bundles.values(): valid &= common[cols].replace([np.inf,-np.inf],np.nan).notna().all(axis=1).to_numpy()
    common=common.loc[valid]; y=common.target.astype(int)
    rows=[{'model':'Always up baseline',**scores(y,np.ones(len(y)),np.ones(len(y)))}]
    for name,(est,cols) in bundles.items():
        rows.append({'model':name,**scores(y,est.predict(common[cols]),est.predict_proba(common[cols])[:,1])})
    for row in rows: row.update(test_rows=len(y),test_start=str(common.date.min().date()),test_end=str(common.date.max().date()))
    pd.DataFrame(rows).to_csv(root/COMMON_COMPARISON,index=False)
    common[['symbol','date','target']].to_csv(report/'common_test_keys.csv',index=False)
    print('Saved model, XGBoost report and same-row comparison.')
    return pd.DataFrame(rows)
