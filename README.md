# InkRead — Handwritten Digit and Character Recognition System

College Project 7. The app recognizes English alphabetic characters (case-insensitive A–Z) and digits (0–9) from a drawn glyph, uploaded scanned image, or selected held-out dataset sample. It implements denoising, binarization, segmentation, HOG feature extraction, and a trained multiclass neural network. No GPU or training is necessary to run the included model.

## 1. Windows setup (VS Code)

Extract the ZIP and open the **InkRead** folder in VS Code. Since the developer's AquaRestore environment used Python 3.11, use the same installed Python version:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt --timeout 300 --retries 10
.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501. To restart later, use the last command only. Python 3.12 is also suitable (use py -3.12 to create the environment).

On Mac/Linux: use `python3 -m venv .venv`, then `.venv/bin/python -m pip install -r requirements.txt` and `.venv/bin/python -m streamlit run app.py`.

## 2. Live demonstration

1. Select Draw, draw a character, and click **Recognize drawing**. The custom canvas supports a mouse and touch, undo, clear and adjustable strokes. Predictions refresh when submitted.
2. Select **Digits 0–9** if drawing digits only, or **Letters A–Z** for alphabet examples. Combined mode supports both but similar shapes may be ambiguous.
3. Choose Upload image for scanned handwritten characters. Keep the background plain and letters separated.
4. Enable Single character for an isolated glyph. Disable it to segment multiple spaced glyphs in left-to-right, top-to-bottom order. Avoid cursive, touching characters and lines that overlap.
5. Inspect prediction scores, alternatives, annotated boxes, binarized image and normalized crops.
6. Export recognized text and CSV. The Model evaluation tab displays actual held-out evaluation metrics, loss curve, class metrics, and confusion matrix.

## 3. Flow

```mermaid
flowchart TD
 A[Draw or upload image] --> B[Grayscale and Gaussian denoising]
 B --> C[Foreground polarity and Otsu threshold]
 C --> D[Remove tiny components]
 D --> E[Row and column projection segmentation]
 E --> F[Aspect-preserving resize and centered 32 x 32 crop]
 F --> G[HOG + pooled grayscale features]
 G --> H[96-unit ReLU MLP]
 H --> I[Softmax and top 3 labels]
 I --> J[Bounding boxes, text and CSV]
```

- Gaussian smoothing reduces noise.
- Otsu selects a binarization threshold automatically; border brightness selects light or dark ink.
- Connected-component area filtering removes small specks.
- Projection segmentation separates spaced glyphs in rows. It is deliberately simple and does not solve touching/cursive text.
- Normalization preserves aspect ratio and centers the glyph on a 32×32 patch.
- HOG uses 4×4 cells with nine unsigned gradient bins and overlapping block L2 normalization; 324 gradient features plus 64 pooled intensity features give 388 inputs.
- Model: fully connected 388 → 96 ReLU → 36 logits, trained with scikit-learn MLPClassifier (Adam, early stopping). Inference uses only NumPy, with weights stored in model.npz, not pickle. It is a classical-feature neural classifier, not a CNN.
- Softmax scores are model estimates, not calibrated probabilities of correctness.

## 4. Actual evaluation

The bundled model was trained on 32,400 examples sampled from the designated MNIST and EMNIST Letters training splits (900 per class). Evaluation used 10,800 examples from the designated test splits (300 per class). Training and test data were kept separate. The model performed 27 epochs with early stopping.

| Evaluation setting | Accuracy |
|---|---:|
| Combined 36-class recognition | 84.70% |
| Digit-only (restricted 0–9) | 97.60% |
| Letter-only (restricted A–Z) | 88.44% |

Digit-only and letter-only scores use corresponding test characters and restrict the predictions to the correct character set; they are not directly comparable with the combined score. These results refer to the selected test subsets, not the entire standard benchmarks. App-upload and drawing quality will vary. The evaluation used isolated glyphs; performance on whole scanned forms was not independently measured.

Five original held-out dataset examples are bundled for demonstration; they are not training examples. The model report and confusion matrix can be downloaded or inspected in models/metrics.json.

## 5. Dataset and reproducibility

- MNIST: https://yann.lecun.com/exdb/mnist/ — ten handwritten digit classes.
- EMNIST: https://www.nist.gov/itl/products-and-services/emnist-dataset — Letters split, 26 merged uppercase/lowercase categories. The IDX arrays are transposed to display the intended orientation.

The training code uses the original IDX gzip files downloaded from public dataset mirrors (listed in download_datasets.py). The full dataset is not bundled; the model and sample images are. Consult the original dataset terms and cite the dataset authors in your report.

Optional retraining (not necessary to demonstrate):

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-train.txt
.venv\Scripts\python.exe download_datasets.py --output data
.venv\Scripts\python.exe train_model.py --data data --train-per-class 900 --test-per-class 300 --epochs 35
```

The script writes new model weights, evaluation report and demo samples to the project folder. Training time depends on CPU. Keep original files if comparing versions.

## 6. Deploy for access anywhere

Create a new GitHub repository (e.g. InkRead), and upload the **contents** of this folder, including models, assets, canvas/index.html, app.py and requirements.txt. Do not upload .venv, __pycache__, downloaded data, or .pytest_cache.
At https://share.streamlit.io select Deploy a public app from GitHub:
- Repository: your GitHub username/InkRead
- Branch: main
- Main file: app.py
- Python: 3.11 (Advanced settings)
- App URL: choose an available subdomain
- Secrets: leave empty

Once deployed, share the resulting Streamlit URL. This project has been tested locally in the development environment; remote deployment needs verification.

## 7. Limitations

Not a general-purpose OCR engine; no cursive segmentation, punctuation, lowercase distinction, non-English alphabet, or guaranteed handwriting interpretation. Similar classes such as O/0, I/1, B/8 may be confused. Low-resolution, skewed, or cluttered images may fail. Model confidence is not independently calibrated, and external handwriting requires additional validation.

## References

- LeCun et al., *Gradient-Based Learning Applied to Document Recognition*, Proceedings of the IEEE, 1998.
- Cohen et al., *EMNIST: Extending MNIST to Handwritten Letters*, IJCNN, 2017.
- Dalal and Triggs, *Histograms of Oriented Gradients for Human Detection*, CVPR, 2005.
- Otsu, *A Threshold Selection Method from Gray-Level Histograms*, IEEE Transactions on Systems, Man, and Cybernetics, 1979.
