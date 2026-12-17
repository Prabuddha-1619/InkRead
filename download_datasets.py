"""Optional: download IDX files for retraining (not needed to use the app)."""
from pathlib import Path
import urllib.request
import argparse
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,default=Path("data"));a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
    mnist="https://raw.githubusercontent.com/hamlinzheng/mnist/master/dataset/"
    emnist="https://raw.githubusercontent.com/akshaybahadur21/Alphabet-Recognition-EMNIST/master/gzip/"
    for base,prefixes in [(mnist,["train","t10k"]),(emnist,["emnist-letters-train","emnist-letters-test"])]:
        for prefix in prefixes:
            for suffix in ["images-idx3-ubyte.gz","labels-idx1-ubyte.gz"]:
                name=f"{prefix}-{suffix}";dest=a.output/name
                if dest.exists():continue
                print("Downloading",name,flush=True)
                with urllib.request.urlopen(base+name,timeout=120) as r:
                    data=r.read()
                if data[:2]!=b"\x1f\x8b":raise ValueError(f"Not valid gzip: {name}")
                dest.write_bytes(data)
if __name__=="__main__":main()
