import numpy as np
import pandas as pd

models = ["BART", "T5", "PEGASUS"]

data = np.array([
    [0.42, 0.38, 2100, 406],   # BART
    [0.36, 0.31, 1200, 242],   # T5
    [0.45, 0.41, 2600, 568]    # PEGASUS
])

weights = np.array([0.35, 0.35, 0.15, 0.15])
criteria = ["max", "max", "min", "min"]

df = pd.DataFrame(
    data,
    columns=["ROUGE1", "ROUGEL", "Time", "Size"],
    index=models
)

norm = np.sqrt((df ** 2).sum())
normalized_df = df / norm
weighted_df = normalized_df * weights

ideal_best, ideal_worst = [], []

for i, c in enumerate(criteria):
    if c == "max":
        ideal_best.append(weighted_df.iloc[:, i].max())
        ideal_worst.append(weighted_df.iloc[:, i].min())
    else:
        ideal_best.append(weighted_df.iloc[:, i].min())
        ideal_worst.append(weighted_df.iloc[:, i].max())

ideal_best = np.array(ideal_best)
ideal_worst = np.array(ideal_worst)

dist_best = np.sqrt(((weighted_df - ideal_best) ** 2).sum(axis=1))
dist_worst = np.sqrt(((weighted_df - ideal_worst) ** 2).sum(axis=1))

topsis_score = dist_worst / (dist_best + dist_worst)

result = pd.DataFrame({
    "TOPSIS_Score": topsis_score,
    "Rank": topsis_score.rank(ascending=False)
}).sort_values("Rank")

print(result)


import matplotlib.pyplot as plt

plt.figure()
plt.bar(result.index, result["TOPSIS_Score"])
plt.title("TOPSIS Score for Text Summarization Models")
plt.ylabel("TOPSIS Score")
plt.show()
