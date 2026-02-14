# Topsis-Text-Classification

This project demonstrates how **TOPSIS (Technique for Order Preference by Similarity to Ideal Solution)** can be used to select the most suitable **pre-trained NLP model** by considering multiple evaluation criteria instead of relying on a single metric like accuracy.

The goal is to make **model selection more practical and balanced**, considering both **performance and efficiency**.

---

## Project Overview

This code is used to select the best pre-trained model for **text classification**.
Different models are compared using multiple factors instead of only accuracy.

The models compared are:

* ALBERT
* DistilBERT
* BERT
* RoBERTa

Each model is evaluated using:

* Accuracy (Benefit)
* F1-Score (Benefit)
* Inference Time (Cost)
* Model Size (Cost)

These values are stored in a **decision matrix**.

---

## Methodology

### Step 1: Decision Matrix

All evaluation metrics are collected into a structured table.

### Step 2: Normalization

Values are normalized so that all metrics can be compared fairly.

### Step 3: Weights Assignment

Weights are assigned based on importance of criteria.

Example:

* Accuracy → High importance
* F1-Score → High importance
* Inference Time → Medium importance
* Model Size → Medium importance

### Step 4: TOPSIS Calculation

TOPSIS computes a score for each model based on:

* Distance from ideal best solution
* Distance from ideal worst solution

The model with the **highest TOPSIS score** is selected.

---

## Result

From the TOPSIS evaluation:

**ALBERT is selected as the most suitable model**, providing a strong balance between performance and efficiency.

---

## Visualization

The project includes:

* Bar charts for model comparison
* Scatter plots for performance vs efficiency

Example output:

![TOPSIS Result](Figure_1.png)

---

## Text Summarization using TOPSIS

This project also evaluates **transformer-based text summarization models** using the same decision-making approach.

Models compared:

* BART
* T5
* PEGASUS

Evaluation metrics:

* ROUGE-1 (Benefit)
* ROUGE-L (Benefit)
* Inference Time (Cost)
* Model Size (Cost)

TOPSIS is applied to select the **optimal summarization model** considering both performance and computational efficiency.

---

## Technologies Used

* Python
* Transformers (HuggingFace)
* NumPy
* Pandas
* Matplotlib
* TOPSIS Method

---

## How to Run

Install dependencies:

```
pip install transformers torch pandas numpy matplotlib
```

Run:

```
python topsis_summarization.py
```

---

## Learning Outcome

This project demonstrates:

* Multi-criteria decision making in ML model selection
* Practical use of TOPSIS
* Evaluation of transformer models
* Trade-off between performance and efficiency
