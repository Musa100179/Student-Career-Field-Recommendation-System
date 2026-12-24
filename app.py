import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="17-Class Student Career Advisor",
    page_icon="🎓",
    layout="wide",
)


def resolve_file(filename, preferred_folder):
    folder_path = os.path.join(preferred_folder, filename)
    if os.path.exists(folder_path):
        return folder_path
    if os.path.exists(filename):
        return filename
    return folder_path


@st.cache_resource
def load_assets():
    meta_path = resolve_file("meta.json", "artifacts")
    prep_path = resolve_file("preprocessor.joblib", "artifacts")
    enc_path = resolve_file("target_encoder.joblib", "artifacts")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    preprocessor = joblib.load(prep_path)
    target_encoder = joblib.load(enc_path)

    models = {}
    cnn_path = resolve_file("cnn_model.keras", "artifacts")
    if os.path.exists(cnn_path):
        models["1D CNN (balanced)"] = load_model(cnn_path)

    gnb_path = resolve_file("gnb_model.joblib", "artifacts")
    if os.path.exists(gnb_path):
        models["Gaussian NB"] = joblib.load(gnb_path)

    knn_path = resolve_file("knn_model.joblib", "artifacts")
    if os.path.exists(knn_path):
        models["KNN (k=15, weighted)"] = joblib.load(knn_path)

    mindist_path = resolve_file("mindist_model.joblib", "artifacts")
    if os.path.exists(mindist_path):
        models["Minimum Distance"] = joblib.load(mindist_path)

    return meta, preprocessor, target_encoder, models


def get_cat_options(preprocessor, col_name, fallback):
    try:
        cat_transformer = preprocessor.named_transformers_["cat"]
        cat_cols = preprocessor.transformers_[1][2]
        if col_name in cat_cols:
            idx = list(cat_cols).index(col_name)
            return list(cat_transformer.categories_[idx])
    except Exception:
        pass
    return fallback


def predict_single_model(input_df, model_name, preprocessor, target_encoder, models):
    X_proc = preprocessor.transform(input_df).astype(np.float32)
    classes = target_encoder.classes_
    clf = models[model_name]

    if model_name == "1D CNN (balanced)":
        probs = clf.predict(X_proc[..., np.newaxis], verbose=0)[0]
    elif hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X_proc)[0]
    else:
        centroids = clf.centroids_
        dists = np.linalg.norm(centroids - X_proc[0], axis=1) + 1e-6
        inv = 1.0 / dists
        probs = inv / np.sum(inv)

    top_idx = int(np.argmax(probs))
    df_probs = pd.DataFrame({
        "Career_Field": classes,
        "Match (%)": np.round(probs * 100, 2),
    }).sort_values("Match (%)", ascending=False).reset_index(drop=True)

    return classes[top_idx], float(probs[top_idx] * 100), df_probs


def main():
    st.title("🎓 Student Career Field Recommendation System (17 Classes)")
    st.caption("1D CNN (Balanced), Gaussian Naive Bayes, KNN, and Minimum Distance")

    try:
        meta, preprocessor, target_encoder, models = load_assets()
    except Exception as e:
        st.error(f"Artifacts load nahi ho sake: {e}")
        st.stop()

    if not models:
        st.error("Koi trained model file (.keras ya .joblib) nahi mili.")
        st.stop()

    feature_cols = meta["feature_cols"]
    acc_map = meta.get("accuracies", {})
    f1_map = meta.get("macro_f1s", {})

    with st.sidebar:
        st.header("⚙️ Model Controls")
        selected_model = st.selectbox("Primary Model", list(models.keys()))
        if selected_model in acc_map:
            st.metric("Test Accuracy", f"{acc_map[selected_model]}%")
        if selected_model in f1_map:
            st.metric("Macro F1-Score", f"{f1_map[selected_model]}%")

    tab_pred, tab_compare, tab_eval = st.tabs([
        "🎯 Career Prediction",
        "⚖️ Models Comparison",
        "📊 Training Graphs & Matrices",
    ])

    with tab_pred:
        c1, c2, c3 = st.columns(3)
        user_data = {}

        with c1:
            user_data["CGPA"] = st.slider("CGPA", 0.0, 4.0, 3.25, 0.05)
            user_data["Attendance_Percentage"] = st.slider("Attendance (%)", 0, 100, 84)
            user_data["Study_Hours_Per_Week"] = st.slider("Study Hours / Week", 0, 60, 20)
            user_data["Academic_Performance"] = st.selectbox(
                "Academic Performance",
                get_cat_options(preprocessor, "Academic_Performance", ["Poor", "Average", "Good", "Excellent"]),
            )
            user_data["University_Year"] = st.selectbox(
                "University Year",
                get_cat_options(preprocessor, "University_Year", ["Freshman", "Sophomore", "Junior", "Senior"]),
            )
            user_data["Major"] = st.selectbox(
                "Major",
                get_cat_options(preprocessor, "Major", ["Computer Science", "Information Technology", "Software Engineering", "Data Science"]),
            )

        with c2:
            user_data["Programming_Skill"] = st.slider("Programming Skill (1-10)", 1, 10, 7)
            user_data["Problem_Solving"] = st.slider("Problem Solving (1-10)", 1, 10, 7)
            user_data["Projects_Completed"] = st.number_input("Projects Completed", 0, 50, 2)
            user_data["Certifications"] = st.number_input("Certifications", 0, 30, 1)
            user_data["Hackathons"] = st.number_input("Hackathons", 0, 30, 0)
            user_data["GitHub_Profile"] = st.selectbox(
                "GitHub Profile",
                get_cat_options(preprocessor, "GitHub_Profile", ["Yes", "No", 0, 1]),
            )

        with c3:
            user_data["Communication_Skills"] = st.slider("Communication Skills (1-10)", 1, 10, 7)
            user_data["Teamwork"] = st.slider("Teamwork (1-10)", 1, 10, 7)
            user_data["Internships"] = st.number_input("Internships", 0, 10, 0)
            user_data["Leadership_Experience"] = st.slider("Leadership Experience (0-10)", 0, 10, 3)
            user_data["English_Proficiency"] = st.selectbox(
                "English Proficiency",
                get_cat_options(preprocessor, "English_Proficiency", ["Basic", "Intermediate", "Advanced"]),
            )
            user_data["LinkedIn_Profile"] = st.selectbox(
                "LinkedIn Profile",
                get_cat_options(preprocessor, "LinkedIn_Profile", ["Yes", "No", 0, 1]),
            )

        extra_defaults = {
            "Age": 21,
            "Gender": "Male",
            "Resume_Score": 72,
            "Interview_Score": 70,
            "Employability_Score": 195.0,
        }
        for col in feature_cols:
            if col not in user_data:
                user_data[col] = extra_defaults.get(col, 0)

        input_df = pd.DataFrame([user_data])[feature_cols]

        if st.button("🚀 Predict Career Field", type="primary"):
            top_role, top_conf, df_probs = predict_single_model(
                input_df, selected_model, preprocessor, target_encoder, models
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Recommended Career_Field", top_role)
            m2.metric("Confidence / Match", f"{top_conf:.1f}%")
            m3.metric("Active Classifier", selected_model)

            st.bar_chart(df_probs.head(10).set_index("Career_Field")["Match (%)"])
            st.dataframe(df_probs, use_container_width=True, hide_index=True)

    with tab_compare:
        comp_rows = []
        for m_name in models.keys():
            role, conf, _ = predict_single_model(input_df, m_name, preprocessor, target_encoder, models)
            comp_rows.append({
                "Model": m_name,
                "Predicted Career_Field": role,
                "Confidence (%)": round(conf, 2),
                "Dataset Test Accuracy (%)": acc_map.get(m_name, "—"),
                "Macro F1 (%)": f1_map.get(m_name, "—"),
            })
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    with tab_eval:
        acc_plot = resolve_file("accuracy_and_f1.png", "plots")
        if os.path.exists(acc_plot):
            st.image(acc_plot, caption="Accuracy vs Macro F1 & 1D CNN Epoch Curve", use_container_width=True)

        cm_files = [
            ("1D CNN (balanced)", "cm_1d_cnn_balanced.png"),
            ("Gaussian NB", "cm_gaussian_nb.png"),
            ("KNN (k=15, weighted)", "cm_knn_k=15_weighted.png"),
            ("Minimum Distance", "cm_minimum_distance.png"),
        ]
        for title, fname in cm_files:
            fpath = resolve_file(fname, "plots")
            if os.path.exists(fpath):
                st.image(fpath, caption=f"Confusion Matrix — {title}", use_container_width=True)


if __name__ == "__main__":
    main()
