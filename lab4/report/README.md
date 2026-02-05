Lab 4. Text classification (Steam reviews)

Задача
Классификация текстовых отзывов Steam на положительные и отрицательные

Данные
Отзывы игр Steam
Текст отзыва -> вход
voted_up (0/1) -> таргет

Этапы
1. Сбор данных через Steam API
2. Очистка и препроцессинг текста (lowercase, токенизация)
3. BPE токенизация (youtokentome)
4. Модель: Embedding + BiLSTM + Linear слои + Dropout
5. Обучение и оценка качества
6. Получение эмбеддингов и визуализация

Метрики
Accuracy, Precision, Recall, F1 на train и test,
а