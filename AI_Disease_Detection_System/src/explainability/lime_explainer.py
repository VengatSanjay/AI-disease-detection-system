import lime
import lime.lime_tabular
import numpy as np

def lime_explain(model, X_train, X_test, feature_names):
    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=np.array(X_train),
        feature_names=feature_names,
        class_names=["No Disease", "Disease"],
        mode="classification"
    )

    exp = explainer.explain_instance(
        data_row=X_test[0],
        predict_fn=model.predict_proba
    )

    exp.show_in_notebook()
