from pathlib import Path
import numpy as np
import pytest
from recognition import *

@pytest.fixture(scope="module")
def model():return Model()

@pytest.mark.parametrize("name",["2","7","A","B","T"])
def test_real_sample(name,model):
    image=decode((ROOT/"assets"/(name+".png")).read_bytes())
    results,mask,annotated=recognize(image,model,single=True)
    assert len(results)==1 and results[0]["label"]==name
    assert mask.shape==image.shape[:2] and annotated.shape==image.shape

def test_blank(model):
    for light in [0,255,150]:
        image=np.full((100,100,3),light,np.uint8)
        assert recognize(image,model)[0]==[]

def test_segment_and_order(model):
    a=decode((ROOT/"assets/2.png").read_bytes())
    b=decode((ROOT/"assets/7.png").read_bytes())
    canvas=np.full((180,360,3),255,np.uint8)
    canvas[20:160,10:150]=a
    canvas[20:160,200:340]=b
    results,mask,_=recognize(canvas,model,"Digits 0–9",False)
    assert "".join(r["label"] for r in results)=="27"

def test_features():
    image=np.zeros((28,28),np.uint8)
    image[4:24,12:16]=255
    f=feature(image)
    assert f.shape==(388,) and np.isfinite(f).all()
    assert normalize(image).shape==(32,32)

def test_restricted_modes(model):
    image=decode((ROOT/"assets/A.png").read_bytes())
    for mode,valid in [("Digits 0–9",LABELS[:10]),("Letters A–Z",LABELS[10:])]:
        results,_,_=recognize(image,model,mode,True)
        assert all(l in valid for l,p in results[0]["top"])

def test_invalid():
    with pytest.raises(Exception):decode(b"not a photo")
