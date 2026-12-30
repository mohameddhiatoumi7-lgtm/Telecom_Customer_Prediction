import sys, warnings, numpy as np, pandas as pd, json
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score, accuracy_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")
df = pd.read_excel(sys.argv[1]); df["Churn"]=df["Churn"].astype(int)
F=["Account length","International plan","Voice mail plan","Number vmail messages","Total day calls","Total day charge","Total eve calls","Total eve charge","Total night calls","Total night charge","Total intl calls","Total intl charge","Customer service calls"]
d=df.copy()
d["International plan"]=(d["International plan"].astype(str).str.lower()=="yes").astype(int)
d["Voice mail plan"]=(d["Voice mail plan"].astype(str).str.lower()=="yes").astype(int)
X=d[F].astype(float); y=d["Churn"].values
# ratio minutes -> charges (tariff) to justify deploy.py bug
for a,b in [("Total day minutes","Total day charge"),("Total eve minutes","Total eve charge"),("Total night minutes","Total night charge"),("Total intl minutes","Total intl charge")]:
    print("ratio",b, round(float((df[b]/df[a].replace(0,np.nan)).median()),4))
rows={}
for seed in [0,1,2,3,4]:
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=seed)
    spw=(ytr==0).sum()/(ytr==1).sum()
    ms={
     "Logistic Regression": Pipeline([("sc",StandardScaler()),("m",LogisticRegression(class_weight="balanced",max_iter=2000))]),
     "Random Forest": RandomForestClassifier(n_estimators=300,min_samples_leaf=2,class_weight="balanced",random_state=seed,n_jobs=-1),
     "Gradient Boosting": GradientBoostingClassifier(n_estimators=200,learning_rate=0.05,max_depth=3,random_state=seed),
     "XGBoost": XGBClassifier(n_estimators=300,learning_rate=0.05,max_depth=4,subsample=0.9,colsample_bytree=0.9,scale_pos_weight=spw,eval_metric="logloss",random_state=seed,n_jobs=4),
    }
    for n,m in ms.items():
        m.fit(Xtr,ytr); p=m.predict_proba(Xte)[:,1]; pr=(p>=0.5).astype(int)
        rows.setdefault(n,[]).append([f1_score(yte,pr),roc_auc_score(yte,p),precision_score(yte,pr),recall_score(yte,pr),accuracy_score(yte,pr)])
    print("seed",seed,"done",flush=True)
out={}
for n,v in rows.items():
    a=np.array(v)
    out[n]={k:[round(float(a[:,i].mean()),4),round(float(a[:,i].std()),4)] for i,k in enumerate(["f1","roc_auc","precision","recall","accuracy"])}
    print(f"{n:22s}", {k:f"{m:.3f}±{s:.3f}" for k,(m,s) in out[n].items()})
json.dump(out,open(sys.argv[2],"w"),indent=1)
