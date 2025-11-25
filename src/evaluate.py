import numpy as np

from src.train import train_logistic_regression


     

def accuracy_score(y_true, y_pred):
    return np.mean(y_true == y_pred)


def roc_auc_score_manual(y_true, y_prob, num_thresholds=100, return_curve=False):
    thresholds = np.linspace(0, 1, num_thresholds)
    tpr_list, fpr_list = [], []
    P = np.sum(y_true == 1)
    N = np.sum(y_true == 0)

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        TP = np.sum((y_pred == 1) & (y_true == 1))
        FP = np.sum((y_pred == 1) & (y_true == 0))
        TPR = TP / P if P > 0 else 0
        FPR = FP / N if N > 0 else 0
        tpr_list.append(TPR)
        fpr_list.append(FPR)

    # Integrate area
    order = np.argsort(fpr_list)
    auc = np.trapz(np.array(tpr_list)[order], np.array(fpr_list)[order])

    if return_curve:
        return auc, fpr_list, tpr_list
    else:
        return auc


def pr_auc_score_manual(y_true, y_prob, num_thresholds=100, return_curve=False):
    thresholds = np.linspace(0, 1, num_thresholds)
    precisions, recalls = [], []
    P = np.sum(y_true == 1)

    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        TP = np.sum((y_pred == 1) & (y_true == 1))
        FP = np.sum((y_pred == 1) & (y_true == 0))
        FN = np.sum((y_pred == 0) & (y_true == 1))
        precision = TP / (TP + FP) if (TP + FP) > 0 else 1
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        precisions.append(precision)
        recalls.append(recall)

    order = np.argsort(recalls)
    auc = np.trapz(np.array(precisions)[order], np.array(recalls)[order])

    if return_curve:
        return auc, precisions, recalls
    else:
        return auc

def evaluate_lambdas_no_libs(X_train, y_train, X_val, y_val, lambdas, alpha=0.01, max_steps=1000):
    results = []
    for lam in lambdas:
        w, b, loss_history = train_logistic_regression(X_train, y_train, alpha=alpha, max_steps=max_steps, lambda_=lam)
        z = X_val @ w + b
        y_prob = 1 / (1 + np.exp(-z))
        y_pred = (y_prob >= 0.5).astype(int)

        acc = accuracy_score(y_val, y_pred)
        roc = roc_auc_score_manual(y_val, y_prob)
        pr = pr_auc_score_manual(y_val, y_prob)

        results.append({
            "lambda": lam,
            "accuracy": acc,
            "roc_auc": roc,
            "pr_auc": pr,
            "final_loss": loss_history[-1]
        })

    return results




def evaluate_model(w, b, X_train, y_train, X_test, y_test, threshold=0.5):
    """
    Evaluate logistic regression model on train and test sets.
    Computes accuracy, confusion matrix, precision, recall, and F1-score.
    """
    # --- Training evaluation ---
    z_train = X_train @ w + b
    y_prob_train = 1 / (1 + np.exp(-z_train))
    y_pred_train = (y_prob_train >= threshold).astype(int)
    acc_train = np.mean(y_pred_train == y_train)

    # --- Test evaluation ---
    z_test = X_test @ w + b
    y_prob_test = 1 / (1 + np.exp(-z_test))
    y_pred_test = (y_prob_test >= threshold).astype(int)
    acc_test = np.mean(y_pred_test == y_test)

    # --- Confusion matrix ---
    tp = np.sum((y_pred_test == 1) & (y_test == 1))
    tn = np.sum((y_pred_test == 0) & (y_test == 0))
    fp = np.sum((y_pred_test == 1) & (y_test == 0))
    fn = np.sum((y_pred_test == 0) & (y_test == 1))

    confusion_matrix = np.array([[tn, fp],
                                 [fn, tp]])

    # --- Precision, recall, F1 ---
    precision = tp / (tp + fp + 1e-15)
    recall = tp / (tp + fn + 1e-15)
    f1 = 2 * precision * recall / (precision + recall + 1e-15)

    # --- Print results ---
    print("Training Accuracy:", acc_train)
    print("Test Accuracy:", acc_test)
    print("\n=== CONFUSION MATRIX ===\n", confusion_matrix)
    print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1-score: {f1:.4f}")

    # --- Return dictionary (optional) ---
    return {
        "train_accuracy": acc_train,
        "test_accuracy": acc_test,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": confusion_matrix
    }



def find_best_threshold(y_true, y_proba, step=0.01):
    """
    Find the threshold that maximizes the F1-score.

    Parameters:
        y_true : array-like of shape (n_samples,)
            True binary labels (0 or 1)
        y_proba : array-like of shape (n_samples,)
            Predicted probabilities for class 1
        step : float, optional (default=0.01)
            Step size for threshold search (0.0 to 1.0)

    Returns:
        best_threshold : float
            Threshold that gives the highest F1-score
        best_f1 : float
            Corresponding F1-score
    """
    best_threshold = 0
    best_f1 = 0
    thresholds = np.arange(0.0, 1.0 + step, step)
    
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        
        TP = np.sum((y_true == 1) & (y_pred == 1))
        FP = np.sum((y_true == 0) & (y_pred == 1))
        FN = np.sum((y_true == 1) & (y_pred == 0))
        
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall    = TP / (TP + FN) if (TP + FN) > 0 else 0
        f1        = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = t
    
    return best_threshold, best_f1


