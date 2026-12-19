import numpy as np


def add_features(X):
    """Same feature engineering as Week 2/3: parent_edu, alcohol, absences_log."""
    X = X.copy()
    X["parent_edu"] = (X["Medu"] + X["Fedu"]) / 2
    X["alcohol"] = (X["Dalc"] + X["Walc"]) / 2
    X["absences_log"] = np.log1p(X["absences"])
    return X.drop(columns=["Medu", "Fedu", "Dalc", "Walc", "absences"])
