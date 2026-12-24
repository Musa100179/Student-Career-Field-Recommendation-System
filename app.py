import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

try:
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except Exception:
    load_model = None
    TF_AVAILABLE = False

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


class JsonPreprocessor:
    """Version-independent preprocessor built from Kaggle training mean, scale & categories."""

    def __init__(self, prep_data):
        self.numeric_cols = list(prep_data.get("numeric_cols", []))
        self.categorical_cols = list(prep_data.get("categorical_cols", []))
        self.feature_cols = list(prep_data.get("feature_cols", self.numeric_cols + self.categorical_cols))

        mean_arr = np.asarray(prep_data.get("mean", []), dtype=np.float32)
        scale_arr = np.asarray(prep_data.get("scale", []), dtype=np.float32)
        scale_arr = np.where(np.abs(scale_arr) < 1e-8, 1.0, scale_arr)

        self.mean = mean_arr
        self.scale = scale_arr
        self.categories = [list(map(str, cats)) for cats in prep_data.get("categories", [])]
        self.cat_options_map = {
            col: cats for col, cats in zip(self.categorical_cols, self.categories)
        }

    def transform(self, df):
        parts = []

        if self.numeric_cols:
            num_vals = []
            for col in self.numeric_cols:
                val = df[col].iloc[0] if col in df.columns else 0.0
                fval = float(pd.to_numeric(pd.Series([val]), errors="coerce").fillna(0.0).iloc[0])
                num_vals.append(fval)
            num_arr = np.asarray(num_vals, dtype=np.float32)
            if len(self.mean) == len(num_arr) and len(self.scale) == len(num_arr):
                num_scaled = (num_arr - self.mean) / self.scale
            else:
                num_scaled = num_arr
            parts.append(num_scaled.reshape(1, -1))

        if self.categorical_cols:
            cat_blocks = []
            for col in self.categorical_cols:
                cats = self.cat_options_map.get(col, [])
                val = str(df[col].iloc[0]) if col in df.columns else ""
                if cats:
                    one_hot = np.zeros(len(cats), dtype=np.float32)
                    if val in cats:
                        one_hot[cats.index(val)] = 1.0
                    cat_blocks.append(one_hot)
            if cat_blocks:
                parts.append(np.hstack(cat_blocks).reshape(1, -1))

        if not parts:
            return np.zeros((1, 1), dtype=np.float32)
        return np.hstack(parts).astype(np.float32)


def align_features(X_proc, clf):
    expected = getattr(clf, "n_features_in_", None)
    if expected is None:
        return X_proc
    curr = X_proc.shape[1]
    if curr == expected:
        return X_proc
    if curr < expected:
        pad = np.zeros((X_proc.shape[0], expected - curr), dtype=np.float32)
        return np.hstack([X_proc, pad])
    return X_proc[:, :expected]


@st.cache_resource
def load_assets():
    meta_path = resolve_file("meta.json", "artifacts")
    prep_json_path = resolve_file("preprocessor_params.json", "artifacts")
    enc_path = resolve_file("target_encoder.joblib", "artifacts")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    if not os.path.exists(prep_json_path):
        raise FileNotFoundError(
            "preprocessor_params.json nahi mili. Kaggle se download kar ke GitHub repo mein upload karein."
        )

    with open(prep_json_path, "r", encoding="utf-8") as f:
        prep_data = json.load(f)

    preprocessor = JsonPreprocessor(prep_data)
    target_encoder = joblib.load(enc_path)

    models = {}
    cnn_path = resolve_file("cnn_model.keras", "artifacts")
    if TF_AVAILABLE and os.path.exists(cnn_path):
        try:
            models["1D CNN (balanced)"] = load_model(cnn_path)
        except Exception:
            pass

    for label, fname in [
        ("Gaussian NB", "gnb_model.joblib"),
        ("KNN (k=15, weighted)", "knn_model.joblib"),
        ("Minimum Distance", "mindist_model.joblib"),
    ]:
        mpath = resolve_file(fname, "artifacts")
        if os.path.exists(mpath):
            try:
                models[label] = joblib.load(mpath)
            except Exception:
                pass

    return meta, preprocessor, target_encoder, models


def get_cat_options(preprocessor, col_name, fallback):
    opts = preprocessor.cat_options_map.get(col_name)
    if opts:
        return opts
    return [str(x) for x in fallback]


def predict_single_model(input_df, model_name, preprocessor, target_encoder, models):
    X_proc = np.asarray(preprocessor.transform(input_df), dtype=np.float32)
    classes = target_encoder.classes_
    clf = models[model_name]

    if model_name == "1D CNN (balanced)":
        expected_len = clf.input_shape[1] if getattr(clf, "input_shape", None) else X_proc.shape[1]
        if expected_len is not None and X_proc.shape[1] != expected_len:
            if X_proc.shape[1] < expected_len:
                X_proc = np.hstack([X_proc, np.zeros((X_proc.shape[0], expected_len - X_proc.shape[1]), dtype=np.float32)])
            else:
                X_proc = X_proc[:, :expected_len]
        probs = np.asarray(clf.predict(X_proc[..., np.newaxis], verbose=0)[0], dtype=np.float64)
    elif hasattr(clf, "predict_proba"):
        X_aligned = align_features(X_proc, clf)
        probs = np.asarray(clf.predict_proba(X_aligned)[0], dtype=np.float64)
    else:
        X_aligned = align_features(X_proc, clf)
        centroids = np.asarray(clf.centroids_, dtype=np.float32)
        dists = np.linalg.norm(centroids - X_aligned[0], axis=1) + 1e-6
        inv = 1.0 / dists
        probs = inv / np.sum(inv)

    probs = np.nan_to_num(probs, nan=0.0)
    if np.sum(probs) <= 0:
        probs = np.ones(len(classes), dtype=np.float64) / len(classes)
    else:
        probs = probs / np.sum(probs)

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
        st.error("Koi trained model file load nahi ho saki.")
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
                get_cat_options(preprocessor, "GitHub_Profile", ["Yes", "No"]),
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
                get_cat_options(preprocessor, "LinkedIn_Profile", ["Yes", "No"]),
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
