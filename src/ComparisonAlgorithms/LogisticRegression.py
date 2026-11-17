#!/usr/bin/python

# Purpose: To train and test the LogisticRegression algorithm on a given dataset
# PreConditions: The first argument to this script is the path to the data file
#   The second argument to this script is the path to the results file (where
#       the results should be stored)
#   The first argument (data file) must contain the substring "LogisticRegression"
#   The "y values" for the data file MUST be named "labels"
# Notes: This script is responsible for splitting up the train and test data
#        This script is responsible for making sure the data passed into it can
#           be used with LogisticRegression. This is done by checking the name
#           of the data file
#        This number of classes MUST be EXACTLY 2

from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.metrics import f1_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_predict
import pandas as pd
import sys
import os

DATA_FILE = sys.argv[1]
RESULTS_FILE = sys.argv[2]

COLUMN_TRANSFORMERS = {
    "breast_cancer.csv": ColumnTransformer(
        [
            (
                "scale",
                StandardScaler(),
                [
                    "Clump_Thickness",
                    "Cell_Size_Uniformity",
                    "Cell_Shape_Uniformity",
                    "Marginal_Adhesion",
                    "Single_Epi_Cell_Size",
                    "Bare_Nuclei",
                    "Bland_Chromatin",
                    "Normal_Nucleoli",
                    "Mitoses",
                ],
            ),
        ],
        verbose_feature_names_out=False,
    ),
    "dataset_31_credit-g.csv": ColumnTransformer(
        [
            (
                "scale",
                StandardScaler(),
                [
                    "duration",
                    "credit_amount",
                    "installment_commitment",
                    "residence_since",
                    "age",
                    "existing_credits",
                    "num_dependents",
                ],
            ),
            (
                "ordinal",
                Pipeline(
                    [
                        (
                            "encode",
                            OrdinalEncoder(
                                categories=[
                                    ["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"],
                                    [
                                        "unemp/unskilled non res",
                                        "unskilled resident",
                                        "skilled",
                                        "high qualif/self emp/mgmt",
                                    ],
                                ]
                            ),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                [
                    "employment",
                    "job",
                ],
            ),
            (
                "one_hot",
                OneHotEncoder(handle_unknown="ignore", drop="if_binary"),
                [
                    "checking_status",
                    "credit_history",
                    "purpose",
                    "savings_status",
                    "personal_status",
                    "other_parties",
                    "property_magnitude",
                    "other_payment_plans",
                    "housing",
                    "own_telephone",
                    "foreign_worker",
                ],
            ),
        ],
        verbose_feature_names_out=False,
    ),
    "dataset_37_diabetes.csv": ColumnTransformer(
        [
            (
                "scale",
                StandardScaler(),
                [
                    "preg",
                    "plas",
                    "pres",
                    "skin",
                    "insu",
                    "mass",
                    "pedi",
                    "age",
                ],
            ),
        ],
        verbose_feature_names_out=False,
    ),
    "dataset_53_heart-statlog.csv": ColumnTransformer(
        [
            (
                "scale",
                StandardScaler(),
                [
                    "age",
                    "resting_blood_pressure",
                    "serum_cholestoral",
                    "maximum_heart_rate_achieved",
                    "oldpeak",
                    "number_of_major_vessels",
                ],
            ),
            (
                "ordinal",
                Pipeline(
                    [
                        (
                            "encode",
                            OrdinalEncoder(
                                categories=[
                                    [1, 2, 3],
                                ]
                            ),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                [
                    "slope",
                ],
            ),
            (
                "one_hot",
                OneHotEncoder(handle_unknown="ignore", drop="if_binary"),
                [
                    "sex",
                    "chest",
                    "fasting_blood_sugar",
                    "resting_electrocardiographic_results",
                    "exercise_induced_angina",
                    "thal",
                ],
            ),
        ],
        verbose_feature_names_out=False,
    ),
    "liver.csv": ColumnTransformer(
        [
            (
                "scale",
                StandardScaler(),
                [
                    "V1",
                    "V3",
                    "V4",
                    "V5",
                    "V6",
                    "V7",
                    "V8",
                    "V9",
                    "V10",
                ],
            ),
            (
                "one_hot",
                OneHotEncoder(handle_unknown="ignore", drop="if_binary"),
                [
                    "V2",
                ],
            ),
        ],
        verbose_feature_names_out=False,
    ),
    "vehicle.csv": ColumnTransformer(
        [
            (
                "scale",
                StandardScaler(),
                [
                    "COMPACTNESS",
                    "CIRCULARITY",
                    "DISTANCE CIRCULARITY",
                    "RADIUS RATIO",
                    "PR.AXIS ASPECT RATIO",
                    "MAX.LENGTH ASPECT RATIO",
                    "SCATTER RATIO",
                    "ELONGATEDNESS",
                    "PR.AXIS RECTANGULARITY",
                    "MAX.LENGTH RECTANGULARITY",
                    "SCALED VARIANCE_MAJOR",
                    "SCALED VARIANCE_MINOR",
                    "SCALED RADIUS OF GYRATION",
                    "SKEWNESS ABOUT_MAJOR",
                    "SKEWNESS ABOUT_MINOR",
                    "KURTOSIS ABOUT_MAJOR",
                    "KURTOSIS ABOUT_MINOR",
                    "HOLLOWS RATIO",
                ],
            ),
        ],
        verbose_feature_names_out=False,
    ),
}


def main() -> None:
    model = LogisticRegression(max_iter=1000)
    data = pd.read_csv(DATA_FILE)

    X = data.drop("labels", axis=1)
    Y = data["labels"]

    column_transformer_key = os.path.basename(DATA_FILE)

    # Set up Pipeline
    cross_validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    preprocesser = COLUMN_TRANSFORMERS[column_transformer_key]
    pipe = Pipeline([("preprocess", preprocesser), ("model", model)])

    # Evaluation
    predictions = cross_val_predict(estimator=pipe, X=X, y=Y, cv=cross_validation)
    classification = classification_report(Y, predictions)

    # Fit final model
    pipe.fit(X, Y)

    # Interpretability
    final_model = pipe.named_steps["model"]
    coefficients = final_model.coef_[0]
    intercept = final_model.intercept_[0]

    features = pipe.named_steps["preprocess"].get_feature_names_out()

    coeffs = pd.DataFrame({"feature": features, "weight": coefficients}).sort_values(
        "weight", ascending=False
    )

    # Save results
    with open(RESULTS_FILE, "w") as f:
        f.write("Classification Report: ")
        f.write("\n")
        f.write(str(classification))
        f.write("Classes: ")
        f.write(str(final_model.classes_))
        f.write("\n")
        f.write("Positive weights favor class: ")
        f.write(str(final_model.classes_[1]))
        f.write("\n")
        f.write("Coefficients: ")
        f.write("\n")
        f.write(str(coeffs.to_string()))
        f.write("\n")
        f.write("Intercept: ")
        f.write(str(intercept))
    return


if __name__ == "__main__":
    main()
