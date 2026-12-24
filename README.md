# Student Career Field Recommendation System (17 Classes)

A pattern recognition project predicting a student's `Career_Field` across **17 career categories** from real student academic, skill, and profile data using:
- **Gaussian Naive Bayes**
- **K-Nearest Neighbors (KNN, distance-weighted)**
- **Minimum Distance Classifier (Nearest Centroid with shrinkage)**
- **1D Convolutional Neural Network (1D CNN with balanced class weights)**

## Project Structure
- `train_17_classes.py` — Trains all 4 classifiers on the Kaggle dataset, handles class imbalance, saves readable evaluation graphs to `plots/`, and exports trained artifacts to `artifacts/`.
- `app.py` — Interactive Streamlit web application for career prediction, multi-model comparison, and viewing evaluation plots.
- `requirements.txt` — Python dependencies.
- `artifacts/` — Saved preprocessor, encoders, metadata, and trained models (generated after training).
- `plots/` — Accuracy/Macro-F1 chart, 1D CNN learning curve, and individual confusion matrices (generated after training).
# App Demonstration Link
https://student-career-field-recommendation-system-zscztlvimcpy4nxoj47.streamlit.app/#student-career-field-recommendation-system-17-class
## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
