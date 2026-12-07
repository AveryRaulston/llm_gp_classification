#!/usr/bin/python

# Purpose: To train and test the RandomForest algorithm on a given dataset
# PreConditions: The first argument to this script is the path to the data file
#   The second argument to this script is the path to the results file (where
#       the results should be stored)
#   The "y values" for the data file MUST be named "labels"
# Notes: This script is responsible for splitting up the train and test data
#        This script is responsible for making sure the data passed into it can
#           be used with RandomForest. This is done by checking the name
#           of the data file
#        The random forest is a black-box reference, not an interpretable baseline.
#           It uses scikit-learn's default hyperparameters, written to the results
#           file because defaults can change between scikit-learn versions
#        Preprocessing is the same as the DecisionTree script's: numeric columns are
#           passed through unscaled, because tree splits only depend on the order of
#           each feature's values
#        The forest is stochastic (bootstrap samples, random feature subsets), but
#           random_state=42 fixes it, so like LogisticRegression and DecisionTree
#           it is run once per dataset. n_jobs=-1 builds the trees in parallel and
#           does not change the results
#        Feature importances are scikit-learn's impurity-based importances from a
#           fit on all of the data. They favor features with many distinct values

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
import pandas as pd
import sys
import os

DATA_FILE = sys.argv[1]
RESULTS_FILE = sys.argv[2]

COLUMN_TRANSFORMERS = {
        'breast_cancer.csv': ColumnTransformer(
            [
                ("numeric", "passthrough", [
                    "Clump_Thickness",
                    "Cell_Size_Uniformity",
                    "Cell_Shape_Uniformity",
                    "Marginal_Adhesion",
                    "Single_Epi_Cell_Size",
                    "Bare_Nuclei",
                    "Bland_Chromatin",
                    "Normal_Nucleoli",
                    "Mitoses",
                ]),
            ],
            verbose_feature_names_out=False,
        ),
        'dataset_31_credit-g.csv': ColumnTransformer(
            [
                ("numeric", "passthrough", [
                    "duration",
                    "credit_amount",
                    "installment_commitment",
                    "residence_since",
                    "age",
                    "existing_credits",
                    "num_dependents",
                ]),
                ("ordinal", OrdinalEncoder(categories=[
                    ["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"],
                    ["unemp/unskilled non res", "unskilled resident",
                     "skilled", "high qualif/self emp/mgmt"],
                ]), [
                    "employment",
                    "job",
                ]),
                ("one_hot", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), [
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
                ]),
            ],
            verbose_feature_names_out=False,
        ),
        'dataset_37_diabetes.csv': ColumnTransformer(
            [
                ("numeric", "passthrough", [
                    "preg",
                    "plas",
                    "pres",
                    "skin",
                    "insu",
                    "mass",
                    "pedi",
                    "age",
                ]),
            ],
            verbose_feature_names_out=False,
        ),
        'dataset_53_heart-statlog.csv': ColumnTransformer(
            [
                ("numeric", "passthrough", [
                    "age",
                    "resting_blood_pressure",
                    "serum_cholestoral",
                    "maximum_heart_rate_achieved",
                    "oldpeak",
                    "number_of_major_vessels",
                ]),
                ("ordinal", OrdinalEncoder(categories=[
                    [1, 2, 3],
                ]), [
                    "slope",
                ]),
                ("one_hot", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), [
                    "sex",
                    "chest",
                    "fasting_blood_sugar",
                    "resting_electrocardiographic_results",
                    "exercise_induced_angina",
                    "thal",
                ]),
            ],
            verbose_feature_names_out=False,
        ),
        'liver.csv': ColumnTransformer(
            [
                ("numeric", "passthrough", [
                    "V1",
                    "V3",
                    "V4",
                    "V5",
                    "V6",
                    "V7",
                    "V8",
                    "V9",
                    "V10",
                ]),
                ("one_hot", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), [
                    "V2",
                ]),
            ],
            verbose_feature_names_out=False,
        ),
        'vehicle.csv': ColumnTransformer(
            [
                ("numeric", "passthrough", [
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
                ]),
            ],
            verbose_feature_names_out=False,
        ),
        'compas.csv': ColumnTransformer(
            [
                ("numeric", "passthrough", [
                    "age",
                    "juv_fel_count",
                    "juv_misd_count",
                    "juv_other_count",
                    "priors_count",
                ]),
                # Already one-hot encoded as 0/1 in the data file, so passed through
                # unscaled like OneHotEncoder's output for the other datasets, with
                # one column per binary feature as drop="if_binary" keeps
                ("binary", "passthrough", [
                    "sex",
                    "race_African-American",
                    "c_charge_degree_F",
                ]),
                # race_Caucasian and c_charge_degree_M are the complements of columns
                # kept above, and age_cat_* is a fixed function of age
                ("drop", "drop", [
                    "race_Caucasian",
                    "c_charge_degree_M",
                    "age_cat_25-45",
                    "age_cat_Greaterthan45",
                    "age_cat_Lessthan25",
                ]),
            ],
            verbose_feature_names_out=False,
        ),
        }

def main() -> None:
    data = pd.read_csv(DATA_FILE)

    X = data.drop("labels", axis=1)
    Y = data["labels"]

    column_transformer_key = os.path.basename(DATA_FILE)

    preprocessor = COLUMN_TRANSFORMERS[column_transformer_key]
    model = RandomForestClassifier(random_state=42, n_jobs=-1)
    pipe = Pipeline([("preprocessing", preprocessor), ("model", model)])

    cross_validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    predictions = cross_val_predict(pipe, X, Y, cv=cross_validation)

    classification = classification_report(Y, predictions)

    pipe.fit(X, Y)
    final_model = pipe.named_steps['model']
    importances = pd.DataFrame({
        "feature": pipe.named_steps['preprocessing'].get_feature_names_out(),
        "importance": final_model.feature_importances_,
    }).sort_values("importance", ascending=False)

    with open(RESULTS_FILE, "w") as f:
        f.write("Classification Report: ")
        f.write("\n")
        f.write(str(classification))
        f.write("\n")
        f.write("Model Settings: ")
        f.write("\n")
        f.write(str(final_model.get_params()))
        f.write("\n\n")
        f.write("Feature Importances (impurity-based, fit on all data): ")
        f.write("\n")
        f.write(importances.to_string(index=False))
        f.write("\n")

    return


if __name__ == "__main__":
    main()
