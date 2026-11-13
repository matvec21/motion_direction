# Эксперименты текущей статьи

## Быстрый воспроизводимый пакет

Из корня репозитория:

```powershell
python code/run_quick.py
python -m pytest -q code/tests
```

Нужны Python, numpy, opencv-python, pandas, matplotlib и pytest. `quick_experiment.py` считает 600 оценок существующим решателем на случайных 3D-точках. `learning_curve.py` считает адаптацию на 10 потоках, сохраняя точки обучения и независимой проверки раздельно. `plot_quick.py` читает CSV/JSON и строит изображения, не запускает оцениватель. Главный `run_quick.py` вызывает эти модули последовательно.

Числа: `results/quick/`. Иллюстрации: `../paper/figures/`. В `manifest.json` указаны версии библиотек, seed-протокол и SHA256 решателя/архивной сводки. Для копирования исходной сводки нужен соседний `../speedcode20/vio_hybrid/results/midair_summary.json`; её локальная копия уже включена в результаты.

## Полный прогон Mid-Air

Существующий `bias_experiment.py` сохраняет кадровые CSV для 26 конфигураций: 15 вариантов амплитуды, 3 оси, 6 окон, 2 визуальных контроля. Пример:

```powershell
python code/bias_experiment.py --midair E:/midair --out code/results/bias --jobs 4
```

**Этот запуск в текущей работе не выполнялся.** Проверяйте `--runs` и `--trajectories` перед длительным запуском. Скрипт пропускает существующие CSV; при изменении кода или параметров используйте новую выходную папку. Прогоны для измерения скорости на Pi должны выполняться последовательно с контролем температуры. Анализатор `analyze_bias.py`, упоминаемый в исходной документации скрипта, пока отсутствует. Нельзя считать эту команду готовым полным протоколом cross-validation: сетку и разбиения нужно добавить по статье.

## Сборка документов

```powershell
cd paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
cd ../slides
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error one_slide.tex
```

Статья сохраняет исходный шаблон NeurIPS. Слайды — редактируемый LaTeX Beamer, как в исходном репозитории. `build_bibliography.py` собирает краткий обзор и BibTeX из курируемых записей. `fetch_literature.py` — отдельная попытка сверки Crossref, её ответы не являются источником численных результатов.

## Ограничения

Архивные Mid-Air числа условны на валидности каждого метода, а кадровых Mid-Air CSV здесь нет. Нужен пересчёт на общих кадрах. Синтетика не включает реалистичный трекинг, динамические объекты, rolling shutter или натурную вибрацию. Кривая адаптации использует тестовые настройки и точки без пиксельного шума. Исторический эксперимент по задержке находится в `archive/delay_filter/` и не обосновывает новую статью.
