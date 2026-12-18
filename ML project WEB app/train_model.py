import joblib
import sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from features import add_features

CAT_COLS = ["school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob",
            "reason", "guardian", "schoolsup", "famsup", "paid", "activities",
            "nursery", "higher", "internet", "romantic"]

df = pd.read_csv("data/student-por.csv", sep=";")

missing = (df["G3"] == 0) & ((df["G1"] > 0) | (df["G2"] > 0))
df = df[~missing].reset_index(drop=True)

y = df["G3"]
X = df.drop(columns=["G1", "G2", "G3"])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = make_pipeline(
    FunctionTransformer(add_features),
    ColumnTransformer(
        [("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), CAT_COLS)],
        remainder="passthrough"),
    StandardScaler(),
    LinearRegression(),
)

model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Test MAE :", round(mean_absolute_error(y_test, pred), 3), "(notebook: 1.964)")
print("Test RMSE:", round(root_mean_squared_error(y_test, pred), 3), "(notebook: 2.445)")
print("Test R2  :", round(r2_score(y_test, pred), 3), "(notebook: 0.270)")

joblib.dump(model, "model.joblib")

