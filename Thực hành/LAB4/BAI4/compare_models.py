from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer as SklearnTfidfVectorizer
from sklearn.svm import SVC

BAI4_DIR = Path(__file__).resolve().parent
BAI3_DIR = BAI4_DIR.parent / "BAI3"
RESULT_DIR = BAI4_DIR / "result"

if str(BAI3_DIR) not in sys.path:
    sys.path.insert(0, str(BAI3_DIR))

from book_data import CATEGORY_LABELS, load_books, split_by_category
from main import DEFAULT_CSV, compute_classification_metrics, print_metrics
from smo import LinearSVM
from tfidf import TfidfVectorizer as CustomTfidfVectorizer


def evaluate_models(csv_path: Path = DEFAULT_CSV, c: float = 2.0, seed: int = 42):
    books = load_books(csv_path)
    train, test = split_by_category(books, seed=seed)

    train_text = [book.text for book in train]
    test_text = [book.text for book in test]
    train_labels = np.array([CATEGORY_LABELS[book.category] for book in train])
    test_labels = np.array([CATEGORY_LABELS[book.category] for book in test])

    # 1. Mô hình tự code
    custom_vectorizer = CustomTfidfVectorizer().fit(train_text)
    custom_train_x = custom_vectorizer.transform(train_text)
    custom_test_x = custom_vectorizer.transform(test_text)
    custom_model = LinearSVM(c=c).fit(custom_train_x, train_labels)
    custom_pred = custom_model.predict(custom_test_x)
    custom_metrics = compute_classification_metrics(test_labels, custom_pred, CATEGORY_LABELS)

    # 2. Mô hình dùng thư viện
    lib_vectorizer = SklearnTfidfVectorizer()
    lib_train_x = lib_vectorizer.fit_transform(train_text)
    lib_test_x = lib_vectorizer.transform(test_text)
    lib_model = SVC(kernel="linear", C=c).fit(lib_train_x, train_labels)
    lib_pred = lib_model.predict(lib_test_x)
    lib_metrics = compute_classification_metrics(test_labels, lib_pred, CATEGORY_LABELS)

    return custom_metrics, lib_metrics


def plot_comparison(
    custom_metrics: dict[str, dict[str, float]],
    lib_metrics: dict[str, dict[str, float]],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    groups = ["Macro Avg", "Nonfiction", "Fiction"]
    metric_keys = ["precision", "recall", "f1"]
    metric_labels = ["Precision", "Recall", "F1-score"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
    x = np.arange(len(metric_keys))
    width = 0.35

    custom_color = "#2563EB"
    lib_color = "#F59E0B"

    for ax, group in zip(axes, groups):
        custom_vals = [custom_metrics[group][k] for k in metric_keys]
        lib_vals = [lib_metrics[group][k] for k in metric_keys]

        bars_custom = ax.bar(
            x - width / 2,
            custom_vals,
            width,
            label="Tự code",
            color=custom_color,
            edgecolor="white",
        )
        bars_lib = ax.bar(
            x + width / 2,
            lib_vals,
            width,
            label="Thư viện",
            color=lib_color,
            edgecolor="white",
        )

        for bars in (bars_custom, bars_lib):
            for bar in bars:
                height = bar.get_height()
                ax.annotate(
                    f"{height:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )

        ax.set_title(group, fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels, fontsize=10)
        ax.set_ylim(0, 1.12)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Điểm số (0 - 1)", fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False, fontsize=11)
    fig.suptitle(
        "So sánh mô hình SVM tự code và mô hình thư viện (Precision, Recall, F1)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path

def main():
    custom_metrics, lib_metrics = evaluate_models()
    output_path = RESULT_DIR / "model_comparison.png"
    plot_comparison(custom_metrics, lib_metrics, output_path)

if __name__ == "__main__":
    main()
