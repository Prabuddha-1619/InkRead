"""Train a 36-class HOG + one-hidden-layer MLP from MNIST and EMNIST Letters.
Usage: python train_model.py --data PATH (containing the eight IDX gzip files)
"""
import argparse,gzip,json,struct,time
from pathlib import Path
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from recognition import feature, LABELS, ROOT

def idx(path):
    with gzip.open(path,"rb") as f:
        magic, count=struct.unpack(">II",f.read(8))
        if magic==2051:
            h,w=struct.unpack(">II",f.read(8));return np.frombuffer(f.read(),np.uint8).reshape(count,h,w)
        if magic==2049:return np.frombuffer(f.read(),np.uint8).reshape(count)
        raise ValueError(f"Invalid IDX magic {magic}")

def load(data,train):
    def pair(prefix):
        return idx(data/(prefix+"-images-idx3-ubyte.gz")),idx(data/(prefix+"-labels-idx1-ubyte.gz"))
    digit,dy=pair("train" if train else "t10k")
    letter,ly=pair("emnist-letters-"+("train" if train else "test"))
    # EMNIST IDX is column-major relative to natural handwriting orientation.
    letter=letter.transpose(0,2,1)
    return np.concatenate([digit,letter]),np.concatenate([dy.astype(int),ly.astype(int)+9])

def subset(x,y,n,seed):
    rng=np.random.default_rng(seed)
    selected=np.concatenate([rng.choice(np.where(y==c)[0],min(n,np.sum(y==c)),replace=False) for c in range(36)])
    rng.shuffle(selected)
    return x[selected],y[selected]

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--train-per-class",type=int,default=900);p.add_argument("--test-per-class",type=int,default=300);p.add_argument("--epochs",type=int,default=35);a=p.parse_args()
    start=time.time()
    x,y=load(a.data,True); x,y=subset(x,y,a.train_per_class,42)
    xt,yt=load(a.data,False);xt,yt=subset(xt,yt,a.test_per_class,43)
    print("Featurizing",len(x),len(xt),flush=True)
    # Match inference threshold masking without changing aspect ratio.
    import cv2
    def feat(img):
        _,mask=cv2.threshold(img,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        return feature(np.where(mask>0,img,0).astype(np.uint8))
    X=np.stack([feat(im) for im in x]);T=np.stack([feat(im) for im in xt])
    print("Training",X.shape,flush=True)
    model=MLPClassifier(hidden_layer_sizes=(96,),activation="relu",max_iter=a.epochs,early_stopping=True,validation_fraction=.1,n_iter_no_change=6,batch_size=256,random_state=42,learning_rate_init=.002,verbose=True)
    model.fit(X,y)
    w1,w2=model.coefs_;b1,b2=model.intercepts_
    out=ROOT/"models";out.mkdir(exist_ok=True)
    np.savez_compressed(out/"model.npz",w1=w1,b1=b1,w2=w2,b2=b2)
    pred=model.predict(T); probs=model.predict_proba(T)
    digit=yt<10; letter=~digit
    metrics={"dataset":"MNIST digits + EMNIST Letters (case merged)","training_samples":len(y),"test_samples":len(yt),"epochs":int(model.n_iter_),"combined_accuracy":float(accuracy_score(yt,pred)),"digits_only_accuracy":float(accuracy_score(yt[digit],probs[digit,:10].argmax(axis=1))),"letters_only_accuracy":float(accuracy_score(yt[letter],probs[letter,10:].argmax(axis=1)+10)),"confusion_matrix":confusion_matrix(yt,pred,labels=list(range(36))).tolist(),"classification_report":classification_report(yt,pred,labels=list(range(36)),target_names=list(LABELS),output_dict=True,zero_division=0),"seconds":round(time.time()-start,1),"loss_curve":list(map(float,model.loss_curve_))}
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2))
    # Bundle a few genuine held-out samples for offline demonstration.
    for c in [2,7,10,11,29]:
        im=xt[np.where(yt==c)[0][0]]
        cv2.imwrite(str(ROOT/"assets"/(LABELS[c]+".png")),255-cv2.resize(im,(140,140),interpolation=cv2.INTER_CUBIC))
    print({k:v for k,v in metrics.items() if k not in ["confusion_matrix","classification_report","loss_curve"]})
if __name__=="__main__":main()
