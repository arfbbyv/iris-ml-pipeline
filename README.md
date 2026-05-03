# Iris End-to-End Classification Pipeline / Сквозной ML-пайплайн классификации Iris

This README describes the notebook `iris_ete_pipeline.ipynb`.  
Этот README описывает ноутбук `iris_ete_pipeline.ipynb`.

---

## 🇷🇺 Русская версия

### Описание проекта

`iris_ete_pipeline.ipynb` — это учебный end-to-end ML-проект по многоклассовой классификации цветов Iris. В ноутбуке показан полный базовый цикл работы с задачей машинного обучения: загрузка данных, первичный анализ, визуализация, разбиение на train/validation/test, сравнение моделей, подбор гиперпараметров, анализ переобучения и финальная проверка на тестовой выборке.

Проект хорошо подходит для закрепления классического пайплайна из `scikit-learn` перед переходом к более сложным задачам.

### Цель проекта

Построить модель, которая по четырём числовым признакам цветка Iris определяет один из трёх классов:

- `setosa`
- `versicolor`
- `virginica`

### Датасет

Используется встроенный датасет `Iris` из `sklearn.datasets`.

Признаки:

- `sepal length (cm)` — длина чашелистика
- `sepal width (cm)` — ширина чашелистика
- `petal length (cm)` — длина лепестка
- `petal width (cm)` — ширина лепестка

Целевая переменная:

- `target` — числовая метка класса
- `class` — текстовое название класса

Размер датасета:

- 150 строк
- 4 признака
- 3 сбалансированных класса по 50 объектов
- пропусков нет

### Что делает ноутбук

1. Загружает данные Iris через `load_iris()`.
2. Создаёт `pandas.DataFrame` с признаками, target и названием класса.
3. Проводит первичный анализ данных:
   - размер датасета;
   - статистическое описание признаков;
   - проверка количества классов;
   - проверка пропусков.
4. Визуализирует распределения признаков по классам.
5. Строит heatmap корреляций признаков.
6. Делит данные на выборки:
   - train — 96 строк;
   - validation — 24 строки;
   - test — 30 строк.
7. Использует `stratify`, чтобы сохранить одинаковое распределение классов в выборках.
8. Создаёт baseline-модель через `DummyClassifier`.
9. Сравнивает несколько моделей:
   - Logistic Regression L2;
   - Logistic Regression L1;
   - SVM RBF;
   - KNN;
   - Random Forest.
10. Оценивает модели через 5-fold cross-validation по метрикам:
    - accuracy;
    - macro F1;
    - macro precision;
    - macro recall;
    - gap между train accuracy и CV accuracy.
11. Визуализирует качество моделей и возможное переобучение.
12. Выбирает лучшую модель по F1.
13. Делает подбор гиперпараметров для SVM через `GridSearchCV`.
14. Строит learning curve.
15. Строит confusion matrix на validation и test выборках.
16. Сравнивает финальную модель с baseline.

### Модели

В ноутбуке сравниваются следующие модели:

| Модель | Особенности |
|---|---|
| Logistic Regression L2 | Логистическая регрессия с L2-регуляризацией |
| Logistic Regression L1 | Логистическая регрессия с L1-регуляризацией |
| SVM RBF | Метод опорных векторов с RBF-ядром |
| KNN | Классификация по ближайшим соседям |
| Random Forest | Ансамбль деревьев решений |

Для моделей, чувствительных к масштабу признаков, используется `Pipeline` со `StandardScaler`.

### Основные результаты

Результаты cross-validation:

| Модель | Accuracy | F1 | Precision | Recall | Gap |
|---|---:|---:|---:|---:|---:|
| LogReg L2 | 0.958 | 0.958 | 0.964 | 0.958 | 0.006 |
| LogReg L1 | 0.958 | 0.958 | 0.964 | 0.958 | 0.012 |
| SVM RBF | 0.967 | 0.966 | 0.972 | 0.967 | 0.008 |
| KNN | 0.967 | 0.966 | 0.972 | 0.967 | -0.002 |
| RandomForest | 0.950 | 0.950 | 0.957 | 0.950 | 0.050 |

Лучшая модель по F1 на этапе сравнения:

```text
SVM RBF — F1 = 0.966
```

После `GridSearchCV` лучшие параметры SVM:

```python
{'m__C': 0.1, 'm__gamma': 'scale', 'm__kernel': 'linear'}
```

Лучший CV score после подбора:

```text
0.975
```

Финальный результат на test set:

```text
Final test score: 0.9333
```

Сравнение с baseline:

```text
Baseline:    0.333
Наша модель: 0.933
Улучшение:   +0.600
```

### Интерпретация результата

Модель значительно превосходит baseline. Baseline угадывает только самый частый класс, поэтому на сбалансированном датасете Iris его accuracy примерно равна `0.333`. Финальная модель достигает accuracy около `0.933` на test set.

Так как тестовая выборка маленькая — всего 30 объектов — результат следует воспринимать как учебную демонстрацию правильного ML-процесса, а не как промышленную оценку качества.

### Используемые библиотеки

- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `jupyter`

### Как запустить

1. Клонировать репозиторий или скачать файл `iris_ete_pipeline.ipynb`.
2. Создать виртуальное окружение:

```bash
python -m venv .venv
```

3. Активировать окружение.

Для Windows:

```bash
.venv\Scripts\activate
```

Для macOS/Linux:

```bash
source .venv/bin/activate
```

4. Установить зависимости:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn notebook
```

5. Запустить Jupyter Notebook:

```bash
jupyter notebook iris_ete_pipeline.ipynb
```

Или через JupyterLab:

```bash
pip install jupyterlab
jupyter lab
```

### Структура ноутбука

```text
iris_ete_pipeline.ipynb
│
├── Импорт библиотек
├── Загрузка Iris dataset
├── Создание DataFrame
├── EDA и проверка данных
├── Визуализация распределений
├── Корреляционный анализ
├── Train / validation / test split
├── Baseline model
├── Сравнение моделей через cross-validation
├── Визуализация метрик и overfitting gap
├── GridSearchCV для SVM
├── Learning curve
├── Validation confusion matrix
├── Test evaluation
└── Сравнение с baseline
```

### Чему учит проект

Этот ноутбук помогает понять:

- как строится базовый end-to-end ML-пайплайн;
- зачем нужен baseline;
- зачем отделять test set;
- как использовать validation set;
- как применять cross-validation;
- почему масштабирование признаков нужно делать внутри `Pipeline`;
- как сравнивать несколько моделей по нескольким метрикам;
- как отслеживать переобучение через train/CV gap;
- как использовать `GridSearchCV`;
- как интерпретировать confusion matrix и classification report.

### Возможные улучшения

- Добавить Markdown-объяснения перед каждым блоком кода.
- Сохранить лучшую модель через `joblib`.
- Добавить отдельный файл `requirements.txt`.
- Добавить более подробное объяснение confusion matrix.
- Добавить финальную функцию `predict_flower()` для предсказания класса по новым значениям признаков.
- Оформить ноутбук как полноценный учебный проект с выводами после каждого этапа.

---

## 🇬🇧 English version

### Project description

`iris_ete_pipeline.ipynb` is an educational end-to-end machine learning project for multiclass classification on the Iris dataset. The notebook demonstrates a complete basic ML workflow: data loading, exploratory data analysis, visualization, train/validation/test splitting, model comparison, hyperparameter tuning, overfitting analysis, and final evaluation on the test set.

The project is useful for practicing a classic `scikit-learn` workflow before moving to larger and more complex datasets.

### Project goal

The goal is to build a model that predicts the Iris flower class from four numerical features.

Target classes:

- `setosa`
- `versicolor`
- `virginica`

### Dataset

The project uses the built-in `Iris` dataset from `sklearn.datasets`.

Features:

- `sepal length (cm)`
- `sepal width (cm)`
- `petal length (cm)`
- `petal width (cm)`

Target columns:

- `target` — numeric class label
- `class` — class name

Dataset size:

- 150 rows
- 4 input features
- 3 balanced classes with 50 samples each
- no missing values

### What the notebook does

1. Loads the Iris dataset with `load_iris()`.
2. Creates a `pandas.DataFrame` with features, target, and class names.
3. Performs basic exploratory data analysis:
   - dataset shape;
   - descriptive statistics;
   - class distribution;
   - missing value check.
4. Visualizes feature distributions by class.
5. Builds a correlation heatmap.
6. Splits the data into:
   - train — 96 rows;
   - validation — 24 rows;
   - test — 30 rows.
7. Uses stratified splitting to preserve class distribution.
8. Creates a baseline model with `DummyClassifier`.
9. Compares several models:
   - Logistic Regression L2;
   - Logistic Regression L1;
   - SVM RBF;
   - KNN;
   - Random Forest.
10. Evaluates models with 5-fold cross-validation using:
    - accuracy;
    - macro F1;
    - macro precision;
    - macro recall;
    - train accuracy vs. CV accuracy gap.
11. Visualizes model performance and potential overfitting.
12. Selects the best model by F1 score.
13. Tunes SVM hyperparameters with `GridSearchCV`.
14. Plots a learning curve.
15. Builds confusion matrices for validation and test sets.
16. Compares the final model with the baseline.

### Models

The notebook compares the following models:

| Model | Description |
|---|---|
| Logistic Regression L2 | Logistic regression with L2 regularization |
| Logistic Regression L1 | Logistic regression with L1 regularization |
| SVM RBF | Support Vector Machine with RBF kernel |
| KNN | K-Nearest Neighbors classifier |
| Random Forest | Ensemble of decision trees |

Models that are sensitive to feature scale are wrapped in a `Pipeline` with `StandardScaler`.

### Main results

Cross-validation results:

| Model | Accuracy | F1 | Precision | Recall | Gap |
|---|---:|---:|---:|---:|---:|
| LogReg L2 | 0.958 | 0.958 | 0.964 | 0.958 | 0.006 |
| LogReg L1 | 0.958 | 0.958 | 0.964 | 0.958 | 0.012 |
| SVM RBF | 0.967 | 0.966 | 0.972 | 0.967 | 0.008 |
| KNN | 0.967 | 0.966 | 0.972 | 0.967 | -0.002 |
| RandomForest | 0.950 | 0.950 | 0.957 | 0.950 | 0.050 |

Best model by F1 during model comparison:

```text
SVM RBF — F1 = 0.966
```

Best SVM parameters after `GridSearchCV`:

```python
{'m__C': 0.1, 'm__gamma': 'scale', 'm__kernel': 'linear'}
```

Best CV score after tuning:

```text
0.975
```

Final test score:

```text
Final test score: 0.9333
```

Comparison with baseline:

```text
Baseline:    0.333
Our model:   0.933
Improvement: +0.600
```

### Result interpretation

The final model strongly outperforms the baseline. The baseline predicts only the most frequent class, so on the balanced Iris dataset its accuracy is around `0.333`. The final tuned model reaches around `0.933` accuracy on the test set.

Since the test set contains only 30 samples, the score should be treated as an educational demonstration of a correct ML workflow rather than a production-level quality estimate.

### Libraries used

- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `jupyter`

### How to run

1. Clone the repository or download `iris_ete_pipeline.ipynb`.
2. Create a virtual environment:

```bash
python -m venv .venv
```

3. Activate the environment.

On Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

4. Install dependencies:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn notebook
```

5. Start Jupyter Notebook:

```bash
jupyter notebook iris_ete_pipeline.ipynb
```

Or use JupyterLab:

```bash
pip install jupyterlab
jupyter lab
```

### Notebook structure

```text
iris_ete_pipeline.ipynb
│
├── Library imports
├── Iris dataset loading
├── DataFrame creation
├── EDA and data checks
├── Feature distribution visualization
├── Correlation analysis
├── Train / validation / test split
├── Baseline model
├── Model comparison with cross-validation
├── Metrics and overfitting gap visualization
├── GridSearchCV for SVM
├── Learning curve
├── Validation confusion matrix
├── Test evaluation
└── Baseline comparison
```

### What this project teaches

This notebook helps practice:

- building a basic end-to-end ML pipeline;
- creating and using a baseline model;
- keeping a separate test set;
- using a validation set;
- applying cross-validation;
- using `StandardScaler` correctly inside a `Pipeline`;
- comparing several models with multiple metrics;
- checking overfitting through the train/CV gap;
- tuning hyperparameters with `GridSearchCV`;
- interpreting a confusion matrix and classification report.

### Possible improvements

- Add Markdown explanations before each code block.
- Save the best model with `joblib`.
- Add a separate `requirements.txt` file.
- Add a more detailed explanation of the confusion matrix.
- Add a final `predict_flower()` function for making predictions on new inputs.
- Turn the notebook into a fully polished educational project with conclusions after each stage.
