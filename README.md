<div align="center">

<img src="assets/sonar.svg" alt="Animated sonar radar illustration" width="100%"/>

# 🌊 Rock vs Mine Prediction System

[![Typing SVG](https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=22&pause=1000&color=2DE2A6&center=true&vCenter=true&width=620&lines=Sonar+signals+in...;Logistic+Regression+inside...;Rock+or+Mine%3F+Prediction+out!)](https://git.io/typing-svg)

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-numeric-013243?logo=numpy&logoColor=white)
![Colab](https://img.shields.io/badge/Google_Colab-notebook-F9AB00?logo=googlecolab&logoColor=white)
![License](https://img.shields.io/badge/Dataset-CC%20BY%204.0-lightgrey)

**A binary classifier that decides whether a sonar return bounced off a 🪨 rock or a 💣 metal cylinder (mine).**

</div>

---

## 📖 Overview

Sonar pings a target and records the energy that comes back across 60 frequency bands. Rocks and metal cylinders reflect sound differently, so a model can learn to tell them apart from those 60 numbers.

This project trains a **Logistic Regression** model with scikit-learn and wraps it in a small predictive system: paste in 60 readings and it tells you whether the object is a rock or a mine.

## 🗂️ Dataset

**Sonar, Mines vs. Rocks** (UCI Machine Learning Repository, *Connectionist Bench*).

| Property | Value |
|---|---|
| Samples | 208 (111 mines, 97 rocks) |
| Features | 60 continuous values between 0.0 and 1.0 |
| Feature meaning | Energy in a frequency band, integrated over time, from a rising frequency-modulated chirp |
| Labels | `M` = Mine (metal cylinder), `R` = Rock |
| Missing values | None |

**Source:** Sejnowski, T. & Gorman, R. (1988). *Connectionist Bench (Sonar, Mines vs. Rocks)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5T01Q (CC BY 4.0)

Original study: Gorman, R. P. & Sejnowski, T. J. (1988). "Analysis of Hidden Units in a Layered Network Trained to Classify Sonar Targets", *Neural Networks*, 1, 75-89.

## 🔄 Pipeline

```mermaid
flowchart LR
    A[📄 sonar data.csv<br/>208 x 61] --> B[🧹 Split features X<br/>and labels Y]
    B --> C[✂️ Train/Test split<br/>90% / 10%, stratified]
    C --> D[🧠 Logistic Regression<br/>.fit]
    D --> E[📊 Accuracy check]
    E --> F[🔮 Predict new<br/>sonar reading]
    F --> G{{🪨 Rock or 💣 Mine}}
```

1. **Load** the CSV with `pandas` (no header row; column 60 holds the label).
2. **Explore** with `shape`, `describe()`, `value_counts()` and per-class means via `groupby`.
3. **Split** into 90% train and 10% test, stratified so both classes keep their proportions (`random_state=1`).
4. **Train** a `LogisticRegression` model.
5. **Evaluate** with `accuracy_score` on both sets.
6. **Predict** on a single new reading.

## 📈 Results

| Set | Accuracy |
|---|---|
| Training | **83.4%** |
| Test | **76.2%** |

> ⚠️ The test set holds only about 21 samples, so one extra right or wrong prediction moves accuracy by almost 5 points. Treat 76.2% as a rough estimate, not a precise one.

## 🔮 Try the predictive system

```python
input_data = (0.0394, 0.0420, 0.0446, ...)   # 60 sonar readings

arr = np.asarray(input_data).reshape(1, -1)
prediction = model.predict(arr)

print('The Object is a Rock' if prediction[0] == 'R' else 'The object is a Mine')
```

Example output from the notebook:

```
['M']
The object is a Mine
```

## 🚀 Getting started

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install numpy pandas scikit-learn jupyter
jupyter notebook Rock_vs_Mine_Prediction.ipynb
```

1. Download the dataset from [UCI](https://archive.ics.uci.edu/dataset/151/connectionist+bench+sonar+mines+vs+rocks) (the `sonar.all-data` file) and save it as `sonar data.csv`.
2. The notebook reads from `/content/sonar data.csv`, which is the Google Colab path. If you run locally, change it to your own path:
   ```python
   sonar_data = pd.read_csv('sonar data.csv', header=None)
   ```

Or open it in Colab and upload the CSV to the session files.

## 📁 Project structure

```
.
├── Rock_vs_Mine_Prediction.ipynb   # full workflow
├── sonar data.csv                  # dataset (not included, see above)
├── assets/
│   └── sonar.svg                   # animated banner
└── README.md
```

## 🛠️ Ideas for improvement

- Scale the features (`StandardScaler`) and tune `C` in Logistic Regression.
- Use **cross-validation** instead of a single 10% split for a more reliable score.
- Compare with SVM, k-NN and Random Forest. The original paper's nearest-neighbour baseline reached about 82.7%.
- Add a confusion matrix, precision and recall, since a missed mine is costlier than a false alarm.
- Save the trained model with `joblib` and serve it through a small Streamlit app.

## 🙏 Acknowledgements

Dataset by Terry Sejnowski and R. Paul Gorman, hosted by the UCI Machine Learning Repository.

<div align="center">

⭐ If you found this useful, consider starring the repo.

</div>
