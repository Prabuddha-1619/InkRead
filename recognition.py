"""Image processing and portable NumPy inference for handwritten glyphs."""
from pathlib import Path
from io import BytesIO
import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT=Path(__file__).resolve().parent
LABELS="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
def hog_vector(x):
    # 4x4 cells (8 pixels), 9 unsigned orientation bins, 2x2-cell L2 blocks.
    f=x.astype(np.float32)/255
    gx=cv2.Sobel(f,cv2.CV_32F,1,0,ksize=1)
    gy=cv2.Sobel(f,cv2.CV_32F,0,1,ksize=1)
    mag=np.hypot(gx,gy)
    bins=(np.arctan2(gy,gx)*9/np.pi)%9
    lo=np.floor(bins).astype(int)
    frac=bins-lo
    cell=(np.arange(32)[:,None]//8)*4+np.arange(32)[None,:]//8
    hist=np.bincount((cell*9+lo).ravel(),weights=(mag*(1-frac)).ravel(),minlength=144)
    hist+=np.bincount((cell*9+(lo+1)%9).ravel(),weights=(mag*frac).ravel(),minlength=144)
    hist=hist.reshape(4,4,9)
    blocks=np.stack([hist[i:i+2,j:j+2].ravel() for i in range(3) for j in range(3)])
    blocks/=np.sqrt((blocks**2).sum(axis=1,keepdims=True)+1e-6)
    blocks=np.minimum(blocks,.2)
    blocks/=np.sqrt((blocks**2).sum(axis=1,keepdims=True)+1e-6)
    return blocks.ravel().astype(np.float32)

def decode(data):
    with Image.open(BytesIO(data)) as im:
        if im.width*im.height>20_000_000:
            raise ValueError("Image is too large (20 MP limit)")
        im=ImageOps.exif_transpose(im).convert("RGBA")
        bg=Image.new("RGBA",im.size,"white")
        bg.alpha_composite(im)
        bg=bg.convert("RGB")
        bg.thumbnail((1800,1800))
        return np.array(bg)

def preprocess(image):
    """Convert to grayscale, remove noise, choose polarity and Otsu threshold."""
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY) if image.ndim==3 else image.copy()
    if gray.ndim!=2 or gray.dtype!=np.uint8 or min(gray.shape)<2:
        raise ValueError("Expected a uint8 gray/RGB image")
    gray=cv2.GaussianBlur(gray,(3,3),0) if min(gray.shape)>=3 else gray
    border=np.concatenate([gray[0],gray[-1],gray[:,0],gray[:,-1]])
    # Ink is represented as high intensity on dark background.
    ink=255-gray if np.median(border)>127 else gray
    if int(ink.max())-int(ink.min())<12:
        return ink,np.zeros_like(ink)
    _,binary=cv2.threshold(ink,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    n,ids,stats,_=cv2.connectedComponentsWithStats(binary,8)
    clean=np.zeros_like(binary)
    min_area=max(2,int(binary.size*.000015))
    for k in range(1,n):
        if stats[k,cv2.CC_STAT_AREA]>=min_area:
            clean[ids==k]=255
    return ink,clean

def normalize(ink):
    """Crop ink and preserve aspect ratio, center in 32x32 canvas."""
    # Dataset images and thresholded crops are white-on-black.
    if not np.any(ink>25):
        return np.zeros((32,32),np.uint8)
    threshold=max(25,int(ink.max()*.19))
    points=cv2.findNonZero((ink>threshold).astype(np.uint8))
    if points is None:
        return np.zeros((32,32),np.uint8)
    x,y,w,h=cv2.boundingRect(points)
    cropped=ink[y:y+h,x:x+w]
    scale=24/max(w,h)
    nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
    resized=cv2.resize(cropped,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    target=np.zeros((32,32),np.uint8)
    sy,sx=(32-nh)//2,(32-nw)//2
    target[sy:sy+nh,sx:sx+nw]=resized
    return target

def feature(ink):
    x=normalize(ink)
    hog=hog_vector(x)
    pixels=cv2.resize(x,(8,8),interpolation=cv2.INTER_AREA).ravel().astype(np.float32)/255
    return np.concatenate([hog,pixels]).astype(np.float32)

def runs(bits,gap=0):
    active=np.flatnonzero(bits)
    if not len(active):return []
    chunks=np.split(active,np.where(np.diff(active)>gap+1)[0]+1)
    return [(int(a[0]),int(a[-1])+1) for a in chunks]

def segment(mask,single=False):
    """Read separated glyphs in row-major order by row/column projections."""
    if not np.any(mask):return []
    if single:
        x,y,w,h=cv2.boundingRect(mask)
        return [(x,y,w,h)]
    boxes=[]
    for y0,y1 in runs(mask.any(axis=1),gap=max(2,round(mask.shape[0]*.012))):
        row=mask[y0:y1]
        for x0,x1 in runs(row.any(axis=0),gap=1):
            ys,xs=np.where(row[:,x0:x1]>0)
            if len(xs)<3:continue
            boxes.append((x0+int(xs.min()),y0+int(ys.min()),int(xs.max()-xs.min()+1),int(ys.max()-ys.min()+1)))
    return boxes[:100]

class Model:
    def __init__(self,path=ROOT/"models/model.npz"):
        with np.load(path,allow_pickle=False) as f:
            self.w1=f["w1"];self.b1=f["b1"];self.w2=f["w2"];self.b2=f["b2"]
    def predict(self,ink,mode="Letters & digits"):
        x=feature(ink)
        z=np.maximum(x@self.w1+self.b1,0)@self.w2+self.b2
        indexes=np.arange(36) if mode=="Letters & digits" else (np.arange(10) if mode=="Digits 0–9" else np.arange(10,36))
        scores=z[indexes];p=np.exp(scores-scores.max());p/=p.sum()
        order=np.argsort(p)[::-1][:3]
        return [(LABELS[indexes[i]],float(p[i])) for i in order]

def recognize(image,model,mode="Letters & digits",single=False):
    ink,mask=preprocess(image)
    boxes=segment(mask,single)
    annotated=cv2.cvtColor(image,cv2.COLOR_GRAY2RGB) if image.ndim==2 else image.copy()
    results=[]
    for x,y,w,h in boxes:
        crop=ink[y:y+h,x:x+w].copy()
        crop[mask[y:y+h,x:x+w]==0]=0
        top=model.predict(crop,mode)
        label,score=top[0]
        results.append({"label":label,"confidence":score,"box":(x,y,w,h),"top":top,"normalized":normalize(crop)})
        cv2.rectangle(annotated,(x,y),(x+w-1,y+h-1),(13,125,128),2)
        cv2.putText(annotated,label,(x,max(12,y-3)),cv2.FONT_HERSHEY_SIMPLEX,.6,(13,125,128),2,cv2.LINE_AA)
    return results,mask,annotated
