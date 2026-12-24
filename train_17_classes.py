import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks


def main():
    csv_path = "/kaggle/input/datasets/khan123kh/student-career-success-dataset/student_career_success_dataset.csv"
    target_col = "Career_Field"

    df = pd.read_csv(csv_path)
    df = df.dropna(subset=[target_col]).reset_index(drop=True)

    drop_cols = [
        "Student_ID",
        target_col,
        "Placement_Status",
        "Company_Tier",
        "Placement_Mode",
        "Starting_Salary_USD",
    ]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    X_df = df[feature_cols].copy()

    numeric_cols = []
    categorical_cols = []

    for col in X_df.columns:
        if pd.api.types.is_numeric_dtype(X_df[col]):
            X_df[col] = X_df[col].fillna(X_df[col].median())
            numeric_cols.append(col)
        else:
            X_df[col] = X_df[col].fillna(X_df[col].mode()[0]).astype(str)
            categorical_cols.append(col)

    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(df[target_col].astype(str))
    class_names = target_encoder.classes_
    num_classes = len(class_names)

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ]
    )

    X_train_proc = preprocessor.fit_transform(X_train_df).astype(np.float32)
    X_test_proc = preprocessor.transform(X_test_df).astype(np.float32)

    class_weights_arr = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train,
    )
    class_weight_dict = {i: float(w) for i, w in enumerate(class_weights_arr)}

    # 1. Gaussian Naive Bayes
    gnb_model = GaussianNB(var_smoothing=1e-2)
    gnb_model.fit(X_train_proc, y_train)
    y_pred_gnb = gnb_model.predict(X_test_proc)

    # 2. K-Nearest Neighbors
    knn_model = KNeighborsClassifier(
        n_neighbors=15,
        weights="distance",
        metric="euclidean",
        n_jobs=-1,
    )
    knn_model.fit(X_train_proc, y_train)
    y_pred_knn = knn_model.predict(X_test_proc)

    # 3. Minimum Distance (Nearest Centroid)
    mindist_model = NearestCentroid(metric="euclidean", shrink_threshold=0.2)
    mindist_model.fit(X_train_proc, y_train)
    y_pred_mindist = mindist_model.predict(X_test_proc)

    # 4. 1D CNN
    tf.random.set_seed(42)
    np.random.seed(42)

    X_train_cnn = X_train_proc[..., np.newaxis]
    X_test_cnn = X_test_proc[..., np.newaxis]
    num_features = X_train_proc.shape[1]

    cnn_model = models.Sequential([
        layers.Input(shape=(num_features, 1)),
        layers.Conv1D(filters=64, kernel_size=3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling1D(pool_size=2, padding="same"),
        layers.Dropout(0.25),
        layers.Conv1D(filters=128, kernel_size=3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling1D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation="softmax"),
    ])

    cnn_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    cb_list = [
        callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1),
    ]

    history = cnn_model.fit(
        X_train_cnn,
        y_train,
        validation_split=0.2,
        epochs=40,
        batch_size=128,
        class_weight=class_weight_dict,
        callbacks=cb_list,
        verbose=1,
    )

    y_pred_cnn_probs = cnn_model.predict(X_test_cnn, verbose=0)
    y_pred_cnn = np.argmax(y_pred_cnn_probs, axis=1)

    predictions_dict = {
        "Gaussian NB": y_pred_gnb,
        "KNN (k=15, weighted)": y_pred_knn,
        "Minimum Distance": y_pred_mindist,
        "1D CNN (balanced)": y_pred_cnn,
    }

    accuracies = {}
    macro_f1s = {}
    for name, y_pred in predictions_dict.items():
        acc = accuracy_score(y_test, y_pred)
        mf1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        accuracies[name] = acc
        macro_f1s[name] = mf1
        print(f"\n=== {name} | Acc: {acc*100:.2f}% | Macro F1: {mf1*100:.2f}% ===")
        print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))

    # Save artifacts
    os.makedirs("/kaggle/working/artifacts", exist_ok=True)
    joblib.dump(preprocessor, "/kaggle/working/artifacts/preprocessor.joblib")
    joblib.dump(target_encoder, "/kaggle/working/artifacts/target_encoder.joblib")
    joblib.dump(gnb_model, "/kaggle/working/artifacts/gnb_model.joblib")
    joblib.dump(knn_model, "/kaggle/working/artifacts/knn_model.joblib")
    joblib.dump(mindist_model, "/kaggle/working/artifacts/mindist_model.joblib")
    cnn_model.save("/kaggle/working/artifacts/cnn_model.keras")

    meta = {
        "feature_cols": feature_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "class_names": list(class_names),
        "accuracies": {k: round(float(v * 100), 2) for k, v in accuracies.items()},
        "macro_f1s": {k: round(float(v * 100), 2) for k, v in macro_f1s.items()},
    }
    with open("/kaggle/working/artifacts/meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Save readable plots
    os.makedirs("/kaggle/working/plots", exist_ok=True)
    plt.rcParams.update({"font.size": 11})

    fig, axes = plt.subplots(1, 2, figsize=(18, 6.5))
    model_names = list(accuracies.keys())
    x = np.arange(len(model_names))
    width = 0.36
    acc_vals = [accuracies[m] * 100 for m in model_names]
    f1_vals = [macro_f1s[m] * 100 for m in model_names]

    b1 = axes[0].bar(x - width / 2, acc_vals, width, label="Accuracy (%)", color="#2B5C8F")
    b2 = axes[0].bar(x + width / 2, f1_vals, width, label="Macro F1 (%)", color="#2E8B57")
    axes[0].set_title("17-Class Model Comparison: Accuracy vs Macro F1", fontsize=14, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_names, rotation=15, ha="right", fontsize=11)
    axes[0].set_ylabel("Score (%)", fontsize=12)
    axes[0].set_ylim(0, 105)
    axes[0].legend(fontsize=11)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    for bar, val in zip(b1, acc_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", fontsize=10, fontweight="bold")
    for bar, val in zip(b2, f1_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", fontsize=10, fontweight="bold")

    epochs_range = range(1, len(history.history["accuracy"]) + 1)
    axes[1].plot(epochs_range, [a * 100 for a in history.history["accuracy"]], linewidth=2.2, label="Train Accuracy")
    axes[1].plot(epochs_range, [a * 100 for a in history.history["val_accuracy"]], linewidth=2.2, label="Validation Accuracy")
    axes[1].set_title("1D CNN Accuracy Over Epochs", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Accuracy (%)", fontsize=12)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("/kaggle/working/plots/accuracy_and_f1.png", dpi=300, bbox_inches="tight")
    plt.close()

    for name, y_pred in predictions_dict.items():
        cm_counts = confusion_matrix(y_test, y_pred)
        cm_norm = confusion_matrix(y_test, y_pred, normalize="true") * 100
        annot_labels = np.empty_like(cm_counts, dtype=object)
        for i in range(cm_counts.shape[0]):
            for j in range(cm_counts.shape[1]):
                annot_labels[i, j] = f"{cm_counts[i, j]}\n({cm_norm[i, j]:.0f}%)"

        fig, ax = plt.subplots(figsize=(16, 13))
        sns.heatmap(
            cm_norm,
            annot=annot_labels,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
            cbar_kws={"label": "Row-Normalized Recall (%)"},
            annot_kws={"size": 8},
            linewidths=0.4,
            linecolor="lightgray",
        )
        ax.set_title(f"{name} — Confusion Matrix (Count & Row %)", fontsize=15, fontweight="bold", pad=14)
        ax.set_xlabel("Predicted Career_Field", fontsize=12, labelpad=10)
        ax.set_ylabel("Actual Career_Field", fontsize=12, labelpad=10)
        ax.tick_params(axis="x", rotation=40, labelsize=10)
        ax.tick_params(axis="y", rotation=0, labelsize=10)
        for label in ax.get_xticklabels():
            label.set_ha("right")

        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace(",", "")
        plt.savefig(f"/kaggle/working/plots/cm_{safe_name}.png", dpi=300, bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    main()
