#!/usr/bin/python

# Purpose: To fill in missing values in a given dataset
# PreConditions: The first argument to this script is the path to the raw data file
#   The second argument to this script is the path to the output data file
#       (where the imputed data should be stored)
#   If the data file has missing values, its basename MUST be a key in
#       IMPUTATION_STRATEGIES, and every column with missing values MUST be
#       listed in its entry
# Notes: Each column's strategy is set explicitly, per dataset, in
#           IMPUTATION_STRATEGIES ("median" for numeric columns,
#           "most_frequent" for categorical columns)
#        Blank cells and "?" are both treated as missing
#        Dataset-specific placeholder codes (e.g. 0 meaning "not measured") are
#           listed per column in MISSING_CODES and are treated as missing too
#        A data file with no missing values is written out unchanged
#        A column whose values are all whole numbers after imputation is written
#           as integers, so the output matches the raw file's formatting
#        Imputation uses statistics from the whole file, before any train/test
#           split, so every method in the comparison sees identical data

import pandas as pd
import sys
import os

DATA_FILE = sys.argv[1]
OUTPUT_FILE = sys.argv[2]

MISSING_MARKERS = ["?"]
VALID_STRATEGIES = ["median", "most_frequent"]

MISSING_CODES = {
    "dataset_37_diabetes.csv": {
        "plas": [0],
        "pres": [0],
        "skin": [0],
        "insu": [0],
        "mass": [0],
    },
}

IMPUTATION_STRATEGIES = {
    "breast_cancer.csv": {
        "Clump_Thickness": "median",
        "Cell_Size_Uniformity": "median",
        "Cell_Shape_Uniformity": "median",
        "Marginal_Adhesion": "median",
        "Single_Epi_Cell_Size": "median",
        "Bare_Nuclei": "median",
        "Bland_Chromatin": "median",
        "Normal_Nucleoli": "median",
        "Mitoses": "median",
    },
    "german_credit.csv": {
        "checking_status": "most_frequent",
        "duration": "median",
        "credit_history": "most_frequent",
        "purpose": "most_frequent",
        "credit_amount": "median",
        "savings_status": "most_frequent",
        "employment": "most_frequent",
        "installment_commitment": "median",
        "personal_status": "most_frequent",
        "other_parties": "most_frequent",
        "residence_since": "median",
        "property_magnitude": "most_frequent",
        "age": "median",
        "other_payment_plans": "most_frequent",
        "housing": "most_frequent",
        "existing_credits": "median",
        "job": "most_frequent",
        "num_dependents": "median",
        "own_telephone": "most_frequent",
        "foreign_worker": "most_frequent",
    },
    "dataset_37_diabetes.csv": {
        "preg": "median",
        "plas": "median",
        "pres": "median",
        "skin": "median",
        "insu": "median",
        "mass": "median",
        "pedi": "median",
        "age": "median",
    },
    "dataset_53_heart-statlog.csv": {
        "age": "median",
        "sex": "most_frequent",
        "chest": "most_frequent",
        "resting_blood_pressure": "median",
        "serum_cholestoral": "median",
        "fasting_blood_sugar": "most_frequent",
        "resting_electrocardiographic_results": "most_frequent",
        "maximum_heart_rate_achieved": "median",
        "exercise_induced_angina": "most_frequent",
        "oldpeak": "median",
        "slope": "most_frequent",
        "number_of_major_vessels": "median",
        "thal": "most_frequent",
    },
    "ilpd.csv": {
        "V1": "median",
        "V2": "most_frequent",
        "V3": "median",
        "V4": "median",
        "V5": "median",
        "V6": "median",
        "V7": "median",
        "V8": "median",
        "V9": "median",
        "V10": "median",
    },
    "vehicle.csv": {
        "COMPACTNESS": "median",
        "CIRCULARITY": "median",
        "DISTANCE CIRCULARITY": "median",
        "RADIUS RATIO": "median",
        "PR.AXIS ASPECT RATIO": "median",
        "MAX.LENGTH ASPECT RATIO": "median",
        "SCATTER RATIO": "median",
        "ELONGATEDNESS": "median",
        "PR.AXIS RECTANGULARITY": "median",
        "MAX.LENGTH RECTANGULARITY": "median",
        "SCALED VARIANCE_MAJOR": "median",
        "SCALED VARIANCE_MINOR": "median",
        "SCALED RADIUS OF GYRATION": "median",
        "SKEWNESS ABOUT_MAJOR": "median",
        "SKEWNESS ABOUT_MINOR": "median",
        "KURTOSIS ABOUT_MAJOR": "median",
        "KURTOSIS ABOUT_MINOR": "median",
        "HOLLOWS RATIO": "median",
    },
    "compas.csv": {
        "sex": "most_frequent",
        "age": "median",
        "juv_fel_count": "median",
        "juv_misd_count": "median",
        "juv_other_count": "median",
        "priors_count": "median",
        "age_cat_25-45": "most_frequent",
        "age_cat_Greaterthan45": "most_frequent",
        "age_cat_Lessthan25": "most_frequent",
        "race_African-American": "most_frequent",
        "race_Caucasian": "most_frequent",
        "c_charge_degree_F": "most_frequent",
        "c_charge_degree_M": "most_frequent",
    },
}


def main() -> None:
    data = pd.read_csv(DATA_FILE, na_values=MISSING_MARKERS)
    data_name = os.path.basename(DATA_FILE)

    # Convert dataset-specific placeholder codes to missing values
    codes = MISSING_CODES.get(data_name, {})
    unknown_columns = [c for c in codes if c not in data.columns]
    if len(unknown_columns) > 0:
        sys.exit(
            f"{data_name}: MISSING_CODES columns not in data file: {unknown_columns}"
        )

    for column, column_codes in codes.items():
        is_placeholder = data[column].isin(column_codes)
        data[column] = data[column].mask(is_placeholder)
        print(
            f"{data_name}: {column}: converted {is_placeholder.sum()} "
            f"placeholder value(s) {column_codes} to missing"
        )

    missing_counts = data.isna().sum()
    missing_columns = list(missing_counts[missing_counts > 0].index)

    # Nothing to impute
    if len(missing_columns) == 0:
        data.to_csv(OUTPUT_FILE, index=False)
        print(f"{data_name}: no missing values, written unchanged")
        return

    # Validate the strategies for this dataset
    if data_name not in IMPUTATION_STRATEGIES:
        sys.exit(
            f"{data_name}: has missing values in {missing_columns} "
            f"but no entry in IMPUTATION_STRATEGIES"
        )
    strategies = IMPUTATION_STRATEGIES[data_name]

    unknown_columns = [c for c in strategies if c not in data.columns]
    if len(unknown_columns) > 0:
        sys.exit(f"{data_name}: columns not in data file: {unknown_columns}")

    invalid = {c: s for c, s in strategies.items() if s not in VALID_STRATEGIES}
    if len(invalid) > 0:
        sys.exit(f"{data_name}: invalid strategies {invalid}, use {VALID_STRATEGIES}")

    unlisted_columns = [c for c in missing_columns if c not in strategies]
    if len(unlisted_columns) > 0:
        sys.exit(
            f"{data_name}: columns with missing values have no strategy: "
            f"{unlisted_columns}"
        )

    # Impute
    for column in missing_columns:
        strategy = strategies[column]
        if strategy == "median":
            fill_value = data[column].median()
        else:
            fill_value = data[column].mode()[0]

        data[column] = data[column].fillna(fill_value)

        if (
            pd.api.types.is_numeric_dtype(data[column])
            and (data[column] % 1 == 0).all()
        ):
            data[column] = data[column].astype("int64")

        print(
            f"{data_name}: {column}: filled {missing_counts[column]} "
            f"missing value(s) with {strategy} = {fill_value}"
        )

    # Save results
    data.to_csv(OUTPUT_FILE, index=False)
    return


if __name__ == "__main__":
    main()
