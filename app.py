"""InkRead: CPU-only handwriting recognition."""
import base64,json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from recognition import Model, decode, recognize, LABELS

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title="InkRead | Handwriting Recognition",page_icon="✍️",layout="wide")
st.markdown("""<style>
.block-container{max-width:1200px;padding-top:2rem}
.hero{background:linear-gradient(115deg,#142d42,#176e73);border-radius:16px;padding:26px 30px;color:white;margin-bottom:18px}
.hero h1{color:white;padding:0;margin:0;font-size:2.35rem;letter-spacing:-.04em}
.hero p{color:#d9efee;margin:7px 0 0}
[data-testid="stMetric"]{border:1px solid #d7e3e6;padding:12px;border-radius:10px}
</style><div class="hero"><h1>InkRead</h1><p>Handwritten digit and character recognition · Project 7</p></div>""",unsafe_allow_html=True)

@st.cache_resource
def load_model():return Model()

model=load_model()
metrics=json.loads((ROOT/"models/metrics.json").read_text())
canvas=components.declare_component("inkread_canvas",path=str(ROOT/"canvas"))
with st.sidebar:
    st.header("Recognition settings")
    mode=st.radio("Character set",["Letters & digits","Digits 0–9","Letters A–Z"])
    single=st.toggle("Single character",value=True,help="Disable for separated characters on scanned sheets.")
    st.caption("English letters are case-insensitive; lower and uppercase are mapped to A–Z.")
    st.divider()
    st.write("**Model**")
    st.caption("HOG + pixel features · trained neural network (MLP) · CPU inference")
    st.metric("Combined test accuracy",f"{metrics['combined_accuracy']:.1%}")
    st.caption("Held-out MNIST/EMNIST subset; not a guarantee for every drawing.")

work, performance=st.tabs(["Recognize handwriting","Model evaluation"])
with work:
    input_col,result_col=st.columns([1.05,1])
    image=None
    with input_col:
        st.subheader("Input")
        source=st.radio("Input source",["Draw","Upload image","Dataset sample"],horizontal=True,label_visibility="collapsed")
        if source=="Draw":
            st.caption("Draw one glyph, or disable Single character and draw separated glyphs.")
            value=canvas(key="drawing",default=None)
            if value:
                try:image=decode(base64.b64decode(value.split(",",1)[1]))
                except Exception as exc:st.error(f"Drawing could not be read: {exc}")
        elif source=="Upload image":
            upload=st.file_uploader("Upload handwriting",type=["png","jpg","jpeg","bmp","webp"])
            if upload:
                try:image=decode(upload.getvalue())
                except Exception as exc:st.error(f"Image could not be read: {exc}")
        else:
            sample=st.selectbox("Choose a held-out dataset character",["2","7","A","B","T"])
            image=decode((ROOT/"assets"/(sample+".png")).read_bytes())
        if image is not None and source!="Draw":
            st.image(image,caption="Input image",width="stretch")
    with result_col:
        st.subheader("Recognition result")
        if image is None:st.info("Draw a character or select an image to start.")
        else:
            results,mask,annotated=recognize(image,model,mode,single)
            if not results:st.warning("No handwriting detected. Try a darker stroke and clean background.")
            else:
                text="".join(r["label"] for r in results)
                st.title(text)
                st.caption(f"{len(results)} detected glyph(s) · prediction is an estimate")
                if any(r["confidence"]<.6 for r in results):
                    st.warning("Some predictions have low confidence. Try a clearer image or choose a restricted character set.")
                st.image(annotated,caption="Detected character boundaries",width="stretch")
                table=[{"Position":i+1,"Prediction":r["label"],"Model confidence":round(100*r["confidence"],1),"Alternatives":", ".join(f"{l} ({p:.0%})" for l,p in r["top"][1:])} for i,r in enumerate(results)]
                df=pd.DataFrame(table)
                st.dataframe(df,hide_index=True,width="stretch")
                a,b=st.columns(2)
                a.download_button("Download text",text,"recognized.txt","text/plain",width="stretch")
                b.download_button("Download CSV",df.to_csv(index=False),"predictions.csv","text/csv",width="stretch")
                with st.expander("Preprocessing and classifier details"):
                    st.image(mask,caption="Denoised and binarized foreground",width="stretch")
                    for i,r in enumerate(results[:12]):
                        q,p=st.columns([1,3])
                        q.image(r["normalized"],caption=f"Glyph {i+1} · 32 × 32",width=100)
                        p.bar_chart(pd.DataFrame({"Character":[a for a,b in r["top"]],"Score":[b for a,b in r["top"]]}),x="Character",y="Score")
with performance:
    st.subheader("Held-out dataset evaluation")
    c=st.columns(3)
    for col,label,key in zip(c,["Combined (36 classes)","Digit mode","Letter mode"],["combined_accuracy","digits_only_accuracy","letters_only_accuracy"]):
        col.metric(label,f"{metrics[key]:.2%}")
    st.caption(f"Trained with {metrics['training_samples']:,} examples. Evaluated on {metrics['test_samples']:,} examples from the designated test splits. Digit/letter mode restricts predictions to that set.")
    c1,c2=st.columns(2)
    with c1:
        st.write("**Training loss by epoch**")
        st.line_chart(pd.DataFrame({"Training loss":metrics["loss_curve"]},index=range(1,len(metrics["loss_curve"])+1)))
    with c2:
        st.write("**Per-class precision and recall**")
        report=pd.DataFrame(metrics["classification_report"]).T.loc[list(LABELS),["precision","recall","f1-score","support"]]
        st.dataframe(report,width="stretch")
    with st.expander("36 × 36 confusion matrix"):
        st.caption("Rows are true labels; columns are predicted labels.")
        st.dataframe(pd.DataFrame(metrics["confusion_matrix"],index=list(LABELS),columns=list(LABELS)),width="stretch")
    st.download_button("Download evaluation JSON",json.dumps(metrics,indent=2),"evaluation.json","application/json")
    st.info("This is an isolated-glyph recognizer, not continuous handwriting OCR. Touching characters, cursive words, rotated pages or visually similar symbols (O/0, I/1) may be misclassified.")
