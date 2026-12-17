# Verification results

- Python 3.12 Linux development environment.
- Model training completed: 32,400 real MNIST/EMNIST Letters training examples; 27 epochs; held-out evaluation on 10,800 examples. Combined accuracy 84.7037%, digits-only 97.60%, letters-only 88.4359%. See models/metrics.json for exact confusion matrix, per-class statistics and loss curve.
- All five bundled held-out sample images classified correctly through the complete preprocessing and inference pipeline.
- Two spaced dataset glyphs were combined and correctly segmented/recognized as 27.
- Blank images, malformed inputs, feature sizes, constrained label sets, Streamlit loading, sample selection and mode switching tested.
- pytest: **11 passed, 1 warning**, in 2.90 seconds.
- Streamlit server returned the health endpoint successfully.
- A full graphical browser test of the drawing component could not run because the installed Chromium launcher was missing its browser binary. The drawing component is included but needs a local mouse/touch smoke test before a live presentation.
- No independent full-page handwriting OCR or remote cloud deployment test has been performed.
