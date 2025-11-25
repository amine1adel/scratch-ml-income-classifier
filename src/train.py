
import numpy as np

def train_logistic_regression(X_train, y_train, alpha=0.01, max_steps=1000, lambda_=0.1, verbose=False):
    d = X_train.shape[1]
    w = np.zeros(d)
    b = 0.0
    m = X_train.shape[0]
    loss_history = []

    for i in range(max_steps):
        z = X_train @ w + b
        y_pred = 1 / (1 + np.exp(-z))

        # Avoid log(0)
        y_pred = np.clip(y_pred, 1e-9, 1 - 1e-9)

        # Loss (binary cross-entropy + L2 regularization)
        loss = - (1/m) * (y_train @ np.log(y_pred) + (1 - y_train) @ np.log(1 - y_pred))
        loss += (lambda_ / (2*m)) * np.sum(w**2)
        loss_history.append(loss)

        # Weighted error (for imbalance)
        pos_weight = (len(y_train) / (2 * np.sum(y_train)))
        neg_weight = (len(y_train) / (2 * (len(y_train) - np.sum(y_train))))
        sample_weights = np.where(y_train == 1, pos_weight, neg_weight)

        # Gradients
        error = y_pred - y_train
        dw = (1/m) * (X_train.T @ (sample_weights * error)) + (lambda_ / m) * w
        db = (1/m) * np.sum(sample_weights * error)

        # Update parameters
        w -= alpha * dw
        b -= alpha * db


    return w, b, loss_history



