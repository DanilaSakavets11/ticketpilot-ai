# TicketPilot AI

TicketPilot AI — учебный NLP/ML-проект для автоматической классификации обращений клиентов.

## Категории

- `technical` — технические проблемы
- `payment` — оплата и возвраты
- `account` — аккаунт и доступ
- `delivery` — доставка
- `product` — вопросы о продукте и тарифах

## Как работает

```text
tickets.csv
    ↓
очистка текста
    ↓
train / test
    ↓
TF-IDF
    ↓
Logistic Regression
    ↓
категория + уверенность
```

## Структура

```text
ticketpilot_ai_portfolio/
├── data/
│   └── tickets.csv
├── models/
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Установка

### 1. Создай виртуальное окружение

Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 2. Установи библиотеки

```bash
pip install -r requirements.txt
```

### 3. Запусти

```bash
python main.py
```

После обучения программа предложит ввести новое сообщение клиента.

Пример:

```text
Сообщение: Я не могу войти в аккаунт
Категория: account
Уверенность: ...
```

Для выхода введи:

```text
exit
```

## Что используется

- Python
- pandas
- scikit-learn
- TF-IDF
- Logistic Regression
- Accuracy
- Macro F1
- Classification Report
- Confusion Matrix

## Что можно улучшить дальше

- сравнить Logistic Regression и LinearSVC;
- добавить GridSearchCV;
- добавить определение срочности;
- сделать web-интерфейс;
- подключить Telegram;
- сохранять историю обращений;
- добавить маршрутизацию сотрудникам.

## Важно

Датасет учебный и синтетический. Проект создан для изучения машинного обучения и первого ML-портфолио.
