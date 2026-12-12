# Код статьи

Собственная минимальная реализация. В коде методы обозначены буквами:

- **A** — только по изображениям: пятиточечный метод (существенная матрица);
- **B** — МНК с поворотом от гироскопа (формула (1) статьи);
- **C** — то же с компенсацией смещения гироскопа (раздел 3.4).

| Файл | Что делает |
|---|---|
| `gyrodir/geometry.py` | повороты, методы A и B, линейная модель ошибки `linear_sensitivity` — формула (2) |
| `gyrodir/correction.py` | метод C: оценка смещения по повороту из изображения |
| `gyrodir/tracking.py` | отслеживание точек: Ши–Томази и Лукас–Канаде с проверкой обратного хода |
| `gyrodir/midair.py` | загрузка Mid-Air: изображения и эталон из `sensor_records.hdf5` |
| `experiments/midair_tracks.py` | треки всех траекторий Mid-Air (кэш) |
| `experiments/exp_midair.py` | `windows`: ошибки методов A и B при заданном смещении (рис. 3–5); `drift`: 20-минутная последовательность с дрейфующим смещением, методы B и C (рис. 6) |
| `experiments/example_frame.py` | пара кадров для рисунка постановки задачи (рис. 2) |
| `experiments/exp_real_gyro.py` | реальный гироскоп: смещение в покое (рис. 1) |
| `experiments/exp_real_flight.py` | натурная запись: расхождение методов B и A и его прогноз моделью (разд. 5.1) |
| `../paper/plot_results.py` | все рисунки статьи и числа из текста по сохранённым результатам |
| `fetch_literature.py`, `build_bibliography.py` | метаданные и BibTeX для обзора литературы |

## Запуск

Для рисунков и чисел статьи достаточно последней команды: она читает готовые результаты из `code/results/`. Первые четыре команды заново обрабатывают Mid-Air.

```powershell
pip install -r code/requirements.txt
python code/experiments/midair_tracks.py E:/midair --jobs 4
python code/experiments/exp_midair.py windows E:/midair --jobs 4
python code/experiments/exp_midair.py drift
python code/experiments/example_frame.py --midair E:/midair
python paper/plot_results.py
```

`E:/midair` — папка Mid-Air с `Kite_training/sunny` и `PLE_training/fall` (изображения `color_left` и `sensor_records.hdf5`). Треки занимают около минуты на траекторию, оконный эксперимент — около 4 минут на траекторию, дрейф — около 10 минут.

В git хранятся только результаты, нужные для рисунков. Кэш треков (`results/tracks/`) и промежуточные файлы `results/midair_windows/*.pkl`, нужные для `drift`, создаются заново первыми двумя командами.

Натурные записи в репозиторий не входят: `exp_real_gyro.py` и `exp_real_flight.py` принимают пути к ним аргументами, а их агрегированные результаты лежат в `results/`.
