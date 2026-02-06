Lab 6. Speech vs Noise classification

Задача
Бинарная классификация аудио: речь или шум

Что сделано
- подготовка датасета (LibriSpeech + MUSAN)
- нарезка аудио на сегменты
- извлечение mel-спектрограмм
- обучение простой CNN
- метрики: accuracy, precision, recall, f1, ROC AUC
- confusion matrix
- t-SNE визуализация эмбедингов

Структура
src/config.py  конфиг  
src/data_prep.py  подготовка wav файлов  
src/features.py  извлечение mel и сохранение X.npy/y.npy  
src/dataset.py  Dataset и DataLoader  
src/model.py  CNN модель  
src/train.py  обучение  
src/metrics.py  метрики и графики  
src/visualize.py  t-SNE эмбеддинги 

Порядок запуска : 
python -m src.data_prep
python -m src.features
python -m src.train
python -m src.metrics
python -m src.visualize