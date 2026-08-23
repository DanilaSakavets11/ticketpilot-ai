from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "tickets.csv"
MODELS_DIR = BASE_DIR / "models"
RANDOM_STATE = 42


def load_and_clean_data():
    data = pd.read_csv(DATA_PATH)

    data["text"] = data["text"].fillna("").str.strip()
    data["category"] = data["category"].fillna("").str.strip()
    data["text"] = data["text"].str.replace(r"\s+", " ", regex=True)

    data = data[
        (data["text"] != "") &
        (data["category"] != "")
    ].copy()

    return data


def train_model(data):
    x = data["text"]
    y = data["category"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
    )

    x_train_tfidf = tfidf.fit_transform(x_train)
    x_test_tfidf = tfidf.transform(x_test)

    model = LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE,
    )

    model.fit(x_train_tfidf, y_train)

    predictions = model.predict(x_test_tfidf)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro")

    print("\n=== КАЧЕСТВО МОДЕЛИ ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\n=== CLASSIFICATION REPORT ===")
    print(classification_report(y_test, predictions, zero_division=0))

    print("=== CONFUSION MATRIX ===")
    labels = sorted(y.unique())
    matrix = confusion_matrix(y_test, predictions, labels=labels)

    matrix_df = pd.DataFrame(
        matrix,
        index=[f"real_{label}" for label in labels],
        columns=[f"pred_{label}" for label in labels],
    )
    print(matrix_df)

    MODELS_DIR.mkdir(exist_ok=True)

    joblib.dump(model, MODELS_DIR / "ticket_classifier.joblib")
    joblib.dump(tfidf, MODELS_DIR / "tfidf_vectorizer.joblib")

    return model, tfidf


def predict_ticket(model, tfidf, text):
    clean_text = " ".join(text.strip().split())
    vector = tfidf.transform([clean_text])

    category = model.predict(vector)[0]
    probabilities = model.predict_proba(vector)[0]

    best_index = probabilities.argmax()
    confidence = probabilities[best_index]

    return category, confidence


def main():
    data = load_and_clean_data()

    print("=== TICKETPILOT AI ===")
    print(f"Количество сообщений: {len(data)}")
    print("\nКатегории:")
    print(data["category"].value_counts())

    model, tfidf = train_model(data)

    print("\n=== ПРОВЕРКА НОВЫХ СООБЩЕНИЙ ===")
    print("Напиши сообщение клиента.")
    print("Чтобы выйти, введи: exit")

    while True:
        message = input("\nСообщение: ").strip()

        if message.lower() == "exit":
            print("Готово!")
            break

        if not message:
            print("Сообщение пустое.")
            continue

        category, confidence = predict_ticket(model, tfidf, message)

        print(f"Категория: {category}")
        print(f"Уверенность: {confidence * 100:.2f}%")


if __name__ == "__main__":
    main()
