import joblib
import optuna
import pandas as pd
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold

RANDOM_STATE = 42

# BUILD PIPELINE
def build_pipeline(trial, X):

    categorical_cols = X.select_dtypes(include=["object", "bool"]).columns
    numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns

    # numeric pipeline (HANDLE NaN)
    num_pipeline = SkPipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # categorical pipeline 
    cat_pipeline = SkPipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    ])

    # gabung
    preprocessor = ColumnTransformer([
        ("num", num_pipeline, numerical_cols),
        ("cat", cat_pipeline, categorical_cols)
    ])

    # model + optuna
    model = LogisticRegression(
        C=trial.suggest_float("C", 0.001, 100, log=True),
        penalty=trial.suggest_categorical("penalty", ["l1", "l2"]),
        solver=trial.suggest_categorical("solver", ["liblinear", "saga"]),
        max_iter=trial.suggest_int("max_iter", 500, 2000),
        random_state=RANDOM_STATE
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipeline

# OBJECTIVE
def objective(trial, X, y):

    pipeline = build_pipeline(trial, X)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    score = cross_val_score(
        pipeline,
        X,
        y,
        cv=cv,
        scoring="accuracy"
    ).mean()

    return score

# TRAIN
def train():

    print("Loading data...")

    df = pd.read_csv("data/ingested/train.csv")

    # target
    X = df.drop("Transported", axis=1)
    y = df["Transported"]

    print("Running Optuna...")

    study = optuna.create_study(direction="maximize")

    study.optimize(
        lambda trial: objective(trial, X, y),
        n_trials=20
    )

    print("Best params:", study.best_params)

    # build final pipeline
    pipeline = build_pipeline(study.best_trial, X)

    print("Training final pipeline...")

    pipeline.fit(X, y)

    # save
    MODEL_PATH = Path("models/pipeline.pkl")
    MODEL_PATH.parent.mkdir(exist_ok=True)

    joblib.dump(pipeline, MODEL_PATH)

    print("Pipeline saved to:", MODEL_PATH)


# main
if __name__ == "__main__":
    train()