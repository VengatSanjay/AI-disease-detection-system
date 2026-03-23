import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve

def plot_roc_pr(models, X_test, y_test):
    plt.figure(figsize=(12,5))

    # ROC
    plt.subplot(1,2,1)
    for name, model in models.items():
        y_prob = model.predict_proba(X_test)[:,1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, label=name)

    plt.plot([0,1], [0,1], 'k--')
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()

    # PR
    plt.subplot(1,2,2)
    for name, model in models.items():
        y_prob = model.predict_proba(X_test)[:,1]
        p, r, _ = precision_recall_curve(y_test, y_prob)
        plt.plot(r, p, label=name)

    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()

    plt.tight_layout()
    plt.show()
