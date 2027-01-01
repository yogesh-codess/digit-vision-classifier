import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
from model import fit_evaluate

def main():
    parser=argparse.ArgumentParser(description="Train handwritten digit recognition models")
    parser.add_argument("--out",type=Path,default=Path("artifacts"))
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    model,metrics,samples=fit_evaluate()
    joblib.dump({"model":model,"threshold":metrics["abstention_policy"]["threshold"]},a.out/"model.joblib")
    (a.out/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    (a.out/"samples.json").write_text(json.dumps(samples),encoding="utf-8")
    pd.DataFrame(metrics["confusion_matrix"],index=range(10),columns=range(10)).to_csv(a.out/"confusion_matrix.csv",index_label="actual")
    print(json.dumps({k:v for k,v in metrics.items() if k!="confusion_matrix"},indent=2))

if __name__=="__main__":
    main()
