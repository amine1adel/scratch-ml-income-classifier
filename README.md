---

#  Logistic Regression From Scratch 

This project implements **logistic regression completely from scratch**, using only NumPy — no machine-learning libraries. The model predicts whether a person earns **> $50K** based on demographic and employment features.

---

##  What’s Included

* Sigmoid forward pass
* Binary cross-entropy loss
* Gradient descent
* L2 regularization
* Manual ROC AUC & PR AUC
* Confusion matrix + F1
* Threshold tuning
* Feature importance ranking

Everything is implemented manually for full understanding.

---

##  Final Results

| Metric                | Value    |
| --------------------- | -------- |
| **Final Loss**        | `0.4691` |
| **Training Accuracy** | `0.7928` |
| **Test Accuracy**     | `0.7905` |
| **Best Threshold**    | `0.52`   |
| **Best F1-score**     | `0.6470` |
| **ROC AUC**           | `0.8761` |
| **PR AUC**            | `0.6787` |

---

##  Confusion Matrix

```
[[3483  950]
 [ 269 1117]]
```

* **Precision:** 0.5404
* **Recall:** 0.8059
* **F1:** 0.6470

---

##  Top Features by |weight|

1. education.num
2. marital.status_Married-civ-spouse
3. capital.gain
4. marital.status_Never-married
5. hours.per.week
6. age
7. relationship_Not-in-family
8. relationship_Own-child
9. capital.loss
10. relationship_Unmarried

---

