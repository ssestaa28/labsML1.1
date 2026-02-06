Задача
Обучение AutoEncoder для восстановления изображений MNIST

Структура
src/config.py    импорты + device  
src/dataset.py   MNIST + DataLoader  
src/model.py     AutoEncoder  
src/train.py     обучение (L1 loss)  
src/generate.py  реконструкции и генерация из случайных z  
src/gif.py       latent_interpolation.gif  
src/metrics.py   графики loss, test reconstruction error, histogram ошибок, PSNR  


Запуск
python -m src.train
python -m src.generate
python -m src.gif
python -m src.metrics



Выходные файлы
latent_interpolation.gif сохраняется в текущую директорию запуска.