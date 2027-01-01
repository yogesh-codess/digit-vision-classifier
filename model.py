"""Train/validation/test comparison and abstaining image classification."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

def dataset():
    d = load_digits()
    return d.data, d.target

def partitions(X,y):
    x_dev,x_test,y_dev,y_test=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    x_train,x_val,y_train,y_val=train_test_split(x_dev,y_dev,test_size=.25,stratify=y_dev,random_state=42)
    return x_train,x_val,x_test,y_train,y_val,y_test

def scale_pixels(x):
    """Fixed physical range scaling avoids amplifying near-constant pixels."""
    return np.asarray(x, dtype=float)/16.

def threshold_for(probs,y,target=.98,min_coverage=.60,minimum_threshold=.65):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    candidates = []
    for t in np.unique(np.r_[minimum_threshold,conf[conf>=minimum_threshold]]):
        keep = conf >= t
        if keep.mean()>=min_coverage:
            acc=float((pred[keep]==y[keep]).mean())
            candidates.append((float(t),float(keep.mean()),acc))
    valid=[c for c in candidates if c[2]>=target]
    if not candidates:
        keep = conf >= minimum_threshold
        return {"threshold":minimum_threshold,"validation_coverage":float(keep.mean()),
                "validation_selective_accuracy":float((pred[keep]==y[keep]).mean()) if keep.any() else None,
                "target_met":False}
    selected=max(valid,key=lambda c:(c[1],c[2])) if valid else max(candidates,key=lambda c:(c[2],c[1]))
    return {"threshold":selected[0],"validation_coverage":selected[1],
            "validation_selective_accuracy":selected[2],"target_met":bool(valid)}

def report(model,x,y,threshold):
    probs=model.predict_proba(x)
    pred=model.classes_[probs.argmax(axis=1)]
    covered=probs.max(axis=1)>=threshold
    return {"accuracy":float(accuracy_score(y,pred)),
            "macro_f1":float(f1_score(y,pred,average="macro")),
            "coverage":float(covered.mean()),
            "selective_accuracy":float(accuracy_score(y[covered],pred[covered])) if covered.any() else None}

def fit_evaluate():
    X,y=dataset()
    xt,xv,xs,yt,yv,ys=partitions(X,y)
    candidates={"logistic_regression":make_pipeline(FunctionTransformer(scale_pixels),LogisticRegression(C=4,max_iter=1500,random_state=42)),
                "rbf_svm":make_pipeline(FunctionTransformer(scale_pixels),SVC(C=6,gamma="scale",probability=True,random_state=42))}
    validation={}
    for name,model in candidates.items():
        model.fit(xt,yt)
        validation[name]=float(f1_score(yv,model.classes_[model.predict_proba(xv).argmax(axis=1)],average="macro"))
    winner=max(validation,key=validation.get)
    model=candidates[winner]
    policy=threshold_for(model.predict_proba(xv),yv)
    t=policy["threshold"]
    probs=model.predict_proba(xs)
    predicted=model.classes_[probs.argmax(axis=1)]
    rng=np.random.default_rng(123)
    noise={}
    for sigma in (1.,2.,4.):
        noisy=np.clip(xs+rng.normal(0,sigma,xs.shape),0,16)
        noise[str(sigma)]=report(model,noisy,ys,t)
    result={"dataset":"scikit-learn load_digits (UCI Optical Recognition of Handwritten Digits derived test subset)",
            "rows":len(y),"split_rows":{"train":len(yt),"validation":len(yv),"test":len(ys)},
            "validation_macro_f1":validation,"selected_model":winner,"abstention_policy":policy,
            "test":report(model,xs,ys,t),"noise_stress_test":noise,
            "confusion_matrix":confusion_matrix(ys,predicted,labels=np.arange(10)).tolist()}
    samples=[{"label":int(ys[i]),"pixels":xs[i].astype(int).tolist()} for i in range(min(30,len(ys)))]
    return model,result,samples

def predict(model,threshold,pixels):
    if not isinstance(pixels,list) or len(pixels)!=64 or any(isinstance(x,bool) or not isinstance(x,(int,float)) for x in pixels):
        raise ValueError("Send a flat list of 64 numeric pixel intensities")
    x=np.asarray(pixels,dtype=float)
    if not np.isfinite(x).all() or (x<0).any() or (x>16).any():
        raise ValueError("Pixel intensities must be finite and within 0–16")
    if x.max()==0:
        return {"prediction":None,"candidate":None,"confidence":0.,"abstained":True,"probabilities":[]}
    probs=model.predict_proba(x.reshape(1,64))[0]
    top=int(np.argmax(probs)); confidence=float(probs[top]); candidate=int(model.classes_[top])
    accept=confidence>=threshold
    return {"prediction":candidate if accept else None,"candidate":candidate,"confidence":confidence,
            "abstained":not accept,"probabilities":[{"digit":int(c),"value":float(p)} for c,p in zip(model.classes_,probs)]}
