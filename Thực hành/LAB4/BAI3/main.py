import argparse
from pathlib import Path

import numpy as np

from book_data import CATEGORY_LABELS, load_books, split_by_category
from smo import LinearSVM
from tfidf import TfidfVectorizer


DEFAULT_CSV = Path(r"D:\UIT\DS102\Thực hành\LAB4\data\books_to_scrape.csv")


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, category_labels: dict[str, int]
) -> dict[str, dict[str, float]]:
    metrics: dict[str, dict[str, float]] = {}
    for category, label in category_labels.items():
        tp = int(np.count_nonzero((y_true == label) & (y_pred == label)))
        fp = int(np.count_nonzero((y_true != label) & (y_pred == label)))
        fn = int(np.count_nonzero((y_true == label) & (y_pred != label)))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        metrics[category] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    num_classes = len(category_labels)
    metrics["Macro Avg"] = {
        "precision": sum(metrics[c]["precision"] for c in category_labels) / num_classes,
        "recall": sum(metrics[c]["recall"] for c in category_labels) / num_classes,
        "f1": sum(metrics[c]["f1"] for c in category_labels) / num_classes,
    }
    return metrics


def print_metrics(metrics: dict[str, dict[str, float]]) -> None:
    print(f"\n{'Lớp':<14} {'Precision':>12} {'Recall':>12} {'F1-score':>12}")
    print("-" * 52)
    for name, scores in metrics.items():
        print(
            f"{name:<14} {scores['precision']:>12.4f} {scores['recall']:>12.4f} {scores['f1']:>12.4f}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Phân loại sách Fiction và Nonfiction bằng TF-IDF và SMO."
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Đường dẫn đến tệp CSV")
    parser.add_argument("--c", type=float, default=2.0, help="Hệ số phạt vi phạm biên")
    parser.add_argument("--seed", type=int, default=42, help="Hãy chọn số đúng")
    parser.add_argument("--title", default="", help="Tiêu đề sách cần phân loại")
    parser.add_argument("--description", default="", help="Mô tả sách cần phân loại")
    args = parser.parse_args()

    books = load_books(args.csv)
    train, test = split_by_category(books, seed=args.seed)
    train_text = [book.text for book in train]
    vectorizer = TfidfVectorizer().fit(train_text)
    train_features = vectorizer.transform(train_text)
    test_features = vectorizer.transform([book.text for book in test])
    train_labels = np.array([CATEGORY_LABELS[book.category] for book in train])
    test_labels = np.array([CATEGORY_LABELS[book.category] for book in test])
    model = LinearSVM(c=args.c).fit(train_features, train_labels)

    predicted = model.predict(test_features)
    correct = np.count_nonzero(predicted == test_labels)
    majority_label = max(
        CATEGORY_LABELS.values(), key=lambda label: np.count_nonzero(train_labels == label)
    )
    baseline = np.count_nonzero(test_labels == majority_label)

    print(f"Huấn luyện: {len(train)} | Kiểm tra: {len(test)} | Số lần SMO cập nhật cặp: {model.updates}")
    print(f"Độ chính xác: {correct}/{len(test)} ({correct / len(test):.1%})")
    print(f"Luôn đoán lớp đông nhất: {baseline}/{len(test)} ({baseline / len(test):.1%})")
    print(f"{'Nhãn thật':<14} {'Đoán Nonfiction':>20} {'Đoán Fiction':>18}")
    for category, label in CATEGORY_LABELS.items():
        counts = [
            np.count_nonzero((test_labels == label) & (predicted == value))
            for value in CATEGORY_LABELS.values()
        ]
        print(f"{category:<14} {counts[0]:>20} {counts[1]:>18}")

    metrics = compute_classification_metrics(test_labels, predicted, CATEGORY_LABELS)
    print_metrics(metrics)

    if args.title or args.description:
        features = vectorizer.transform([f"{args.title} {args.description}"])
        category_names = {label: name for name, label in CATEGORY_LABELS.items()}
        print(f"Danh mục dự đoán: {category_names[model.predict(features)[0]]}")

if __name__ == "__main__":
    main()
