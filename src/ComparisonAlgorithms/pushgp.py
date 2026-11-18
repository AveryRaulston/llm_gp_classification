#!/usr/bin/python

# Purpose: To train and test the PushGP algorithm (PyshGP implementation) on a given dataset
# PreConditions: The first argument to this script is the path to the data file
#   The second argument to this script is the path to the results file (where
#       the results should be stored)
#   The "y values" for the data file MUST be named "labels"
#   pyshgp 0.1.8 (the latest release on PyPI) is installed
# Notes: This script is responsible for splitting up the train and test data
#        This script is responsible for making sure the data passed into it can
#           be used with PushGP. This is done by checking the name
#           of the data file
#        This number of classes MUST be EXACTLY 2. The labels are mapped to booleans
#           (True for the second class in sorted order), so a program's error on
#           each training case is 0 if it is correct and 1 if it is wrong
#        PushGP is stochastic, so the 5-fold cross validation is repeated N_RUNS
#           times. The folds are the same as for every other algorithm, only the
#           PushGP seed changes. Each run's out-of-fold predictions are pooled into
#           one macro F1, the same way cross_val_predict does for the other algorithms
#        The program reported for interpretability comes from one extra fit on all
#           of the data with FINAL_MODEL_SEED
#        If a program leaves no boolean on the stack for a case, that case is
#           predicted as the majority class of the training data, and the number of
#           such cases is reported
#        pyshgp 0.1.8 supports Python 3.7 and 3.8 only. Two compatibility fixes make
#           it run on newer versions without editing the library: collections.Sequence
#           and collections.MutableSequence are restored before it is imported, and it
#           is always given writable copies of the arrays
#        Parallelism: the fits (N_RUNS * N_SPLITS cross validation fits plus the
#           final fit) run in N_JOBS parallel processes, one whole fit per process.
#           pyshgp's own parallelism option is NOT used, because it makes results
#           irreproducible. N_JOBS does not change the results, only the run time.
#           The full reasoning is in the "Parallelism" comment in main()
#        The instruction set is pyshgp's core instructions for STACKS without the
#           print instructions (see build_instruction_set)
#        Costs: for every fit, its wall time, the number of generations it ran (fewer
#           than MAX_GENERATIONS if a program got every training case right) and the
#           number of programs it evaluated: POPULATION_SIZE per generation plus one per
#           simplification step. The results file gets a summary over the cross
#           validation fits, the final fit's cost, the totals over all fits and the
#           whole script's wall time. The sum of the fits' wall times is the total
#           compute time across workers; the whole script's wall time is the time
#           waited. With N_JOBS fits running at once, fits can slow each other down if
#           they share CPU cores, so compare wall times from runs made with the same
#           N_JOBS on the same machine
#        The results file is written only after every run has finished
#        This file must not be named pyshgp.py, or it would be imported in place of
#           the pyshgp package

import collections
import collections.abc
collections.Sequence = collections.abc.Sequence
collections.MutableSequence = collections.abc.MutableSequence

import pyshgp
from pyshgp.gp.estimators import PushEstimator
from pyshgp.gp.genome import GeneSpawner
from pyshgp.push.instruction_set import InstructionSet
from sklearn.base import clone
from sklearn.metrics import f1_score, accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.model_selection import StratifiedKFold
from scipy import sparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import time
import numpy as np
import pandas as pd
import sys
import os

DATA_FILE = sys.argv[1]
RESULTS_FILE = sys.argv[2]

# Experiment settings
N_RUNS = 30
N_SPLITS = 5
FINAL_MODEL_SEED = 42
N_JOBS = os.cpu_count()  # parallel fits; does not change the results

# PushGP settings (population size, generations and simplification steps are the
#   pyshgp defaults; selection is lexicase and variation is UMAD, also defaults)
POPULATION_SIZE = 300
MAX_GENERATIONS = 100
SIMPLIFICATION_STEPS = 2000
STACKS = {"float", "int", "bool", "exec"}
ERC_RANGE = (-3.0, 3.0)

COLUMN_TRANSFORMERS = {
        'breast_cancer.csv': ColumnTransformer(
            [
                ("scale", StandardScaler(), [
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
        'german_credit.csv': ColumnTransformer(
            [
                ("scale", StandardScaler(), [
                    "duration",
                    "credit_amount",
                    "installment_commitment",
                    "residence_since",
                    "age",
                    "existing_credits",
                    "num_dependents",
                ]),
                ("ordinal", Pipeline([
                    ("encode", OrdinalEncoder(categories=[
                        ["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"],
                        ["unemp/unskilled non res", "unskilled resident",
                         "skilled", "high qualif/self emp/mgmt"],
                    ])),
                    ("scale", StandardScaler()),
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
        'diabetes.csv': ColumnTransformer(
            [
                ("scale", StandardScaler(), [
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
        'heart.csv': ColumnTransformer(
            [
                ("scale", StandardScaler(), [
                    "age",
                    "resting_blood_pressure",
                    "serum_cholestoral",
                    "maximum_heart_rate_achieved",
                    "oldpeak",
                    "number_of_major_vessels",
                ]),
                ("ordinal", Pipeline([
                    ("encode", OrdinalEncoder(categories=[
                        [1, 2, 3],
                    ])),
                    ("scale", StandardScaler()),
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
        'ilpd.csv': ColumnTransformer(
            [
                ("scale", StandardScaler(), [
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
                ("scale", StandardScaler(), [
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
        }

def to_push_inputs(matrix) -> np.ndarray:
    """Return a dense, writable float array (pyshgp 0.1.8 writes into its inputs)."""
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    return np.array(matrix, dtype=float, copy=True)


def random_float_constant() -> float:
    """Ephemeral random constant generator for the float stack. Defined at module
    level (not as a lambda) so worker processes can pickle it."""
    return float(np.random.uniform(*ERC_RANGE))


def build_instruction_set() -> InstructionSet:
    """pyshgp's core instructions for STACKS, minus the print instructions.

    Print instructions write to pyshgp's stdout, which is never read here: the
    prediction is the top of the bool stack. They cannot affect a prediction and
    would only clutter evolved programs. register_core_by_stack(exclude_stacks=
    {"stdout"}) does not remove them, because pyshgp lists only the printed stack
    (e.g. "int" for print_int) as their required stack, so they are removed by name.
    The removal keeps the remaining instructions in the same order, which the
    spawner's random choices depend on, so fits stay reproducible."""
    instruction_set = InstructionSet().register_core_by_stack(STACKS)
    for name in [n for n in instruction_set if n.startswith("print")]:
        del instruction_set[name]
    return instruction_set


def fit_push_estimator(X_train: np.ndarray, y_train: np.ndarray, seed: int):
    """Fit PushGP on boolean labels and return the estimator and the fit's cost.
    pyshgp draws all of its randomness from numpy's global random generator, so seeding
    it here, at the start of the fit, makes the fit reproducible no matter which process
    runs it or what ran before it."""
    start = time.perf_counter()
    np.random.seed(seed)
    spawner = GeneSpawner(
        n_inputs=X_train.shape[1],
        instruction_set=build_instruction_set(),
        literals=[],
        erc_generators=[random_float_constant],
    )
    estimator = PushEstimator(
        spawner=spawner,
        population_size=POPULATION_SIZE,
        max_generations=MAX_GENERATIONS,
        simplification_steps=SIMPLIFICATION_STEPS,
        parallelism=False,  # pyshgp's parallelism is not reproducible (see main())
        verbose=0,
    )
    estimator.fit(X_train, np.array(y_train, dtype=bool, copy=True).reshape(-1, 1))

    # pyshgp counts the generations it evaluated; each one evaluates the whole
    #   population, and each simplification step evaluates one program
    generations = estimator.search.generation
    cost = {
        "fit_seconds": time.perf_counter() - start,
        "generations": generations,
        "programs_evaluated": POPULATION_SIZE * generations + SIMPLIFICATION_STEPS,
    }
    return estimator, cost


def predict_booleans(estimator: PushEstimator, X: np.ndarray, fallback: bool):
    """Return the boolean predictions and how many cases had no boolean output."""
    predictions = []
    missing = 0
    for output in estimator.predict(X):
        value = output[0]
        if isinstance(value, (bool, np.bool_)):
            predictions.append(bool(value))
        else:
            predictions.append(fallback)
            missing += 1
    return np.array(predictions, dtype=bool), missing


def cross_validation_fit(X_train, y_train, X_test, majority, seed):
    """One cross validation fit, run in a worker process."""
    estimator, cost = fit_push_estimator(X_train, y_train, seed)
    predictions, missing = predict_booleans(estimator, X_test, majority)
    return predictions, missing, cost


def final_fit(X_all, y_all, seed):
    """The final fit on all of the data, run in a worker process."""
    estimator, cost = fit_push_estimator(X_all, y_all, seed)
    return estimator.solution.program.pretty_str(), estimator.solution.total_error, cost


def main() -> None:
    script_start = time.perf_counter()
    data = pd.read_csv(DATA_FILE)

    X = data.drop("labels", axis=1)
    Y = data["labels"]

    column_transformer_key = os.path.basename(DATA_FILE)
    preprocessor = COLUMN_TRANSFORMERS[column_transformer_key]

    classes = np.unique(Y)
    if len(classes) != 2:
        sys.exit(f"{column_transformer_key}: expected 2 classes, found {len(classes)}")
    Y_bool = (Y == classes[1]).to_numpy()

    # Same folds as every other algorithm
    cross_validation = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    folds = list(cross_validation.split(X, Y))

    # Preprocess each fold once (the folds are the same for every run)
    fold_data = []
    for train_index, test_index in folds:
        fold_preprocessor = clone(preprocessor)
        X_train = to_push_inputs(fold_preprocessor.fit_transform(X.iloc[train_index]))
        X_test = to_push_inputs(fold_preprocessor.transform(X.iloc[test_index]))
        y_train = Y_bool[train_index]
        majority = bool(y_train.mean() > 0.5)
        fold_data.append((X_train, y_train, X_test, majority))

    final_preprocessor = clone(preprocessor)
    X_all = to_push_inputs(final_preprocessor.fit_transform(X))

    # Parallelism
    #
    # Why pyshgp's own parallelism (PushEstimator(parallelism=True)) is not used:
    #   It is not reproducible. Tested with pyshgp 0.1.8: two fits with the same seed
    #   produced different programs, and neither matched the serial fit. The pyshgp
    #   source shows two causes:
    #   1. The initial population is generated inside pyshgp's worker processes
    #      (pool.imap_unordered over _spawn_individual). Each worker has its own copy
    #      of numpy's random generator, so seeding this process does not control them,
    #      and which worker creates which individual depends on timing.
    #   2. Evaluated individuals are collected in the order the workers finish
    #      (imap_unordered) and inserted into a list sorted by total error. Programs
    #      with equal error stay in arrival order, so the order of equally good
    #      programs, which selection and the choice of the best program depend on,
    #      changes from run to run.
    #   It also sends the spawner to a separate manager process, so every ERC
    #   generator has to be picklable (a lambda raises an error).
    #
    # What is done instead:
    #   Each fit runs whole and serially in a single worker process, and seeds numpy's
    #   global generator itself at its start (fit_push_estimator). pyshgp draws all of
    #   its randomness from that generator, and nothing else in a worker uses it, so a
    #   fit's result depends only on its data and its seed. It does not depend on which
    #   worker runs it, what that worker ran before, or when it finishes. Results are
    #   matched back to their (run, fold) key, never taken in completion order.
    #   Checked: the results file was byte-for-byte identical with N_JOBS = 1 and
    #   N_JOBS = 2.
    #   The fits are fully independent, so this also scales better than pyshgp's
    #   option, which makes all of its workers wait for each other every generation.
    #
    # Why the "spawn" start method:
    #   Each worker starts as a fresh Python process, so it inherits no random
    #   generator state or threads from this one. The default start method differs
    #   between platforms and Python versions (on Linux it changed from "fork" to
    #   "forkserver" in Python 3.14), so it is named explicitly to behave the same
    #   everywhere. Because workers are spawned, everything they run
    #   (cross_validation_fit, final_fit, random_float_constant) is defined at module
    #   level so it can be pickled, and the data passed to them is plain numpy arrays.
    #   Preprocessing stays in this process: it is deterministic and done once per
    #   fold, not once per fit.
    with ProcessPoolExecutor(max_workers=N_JOBS,
                             mp_context=multiprocessing.get_context("spawn")) as executor:
        final_future = executor.submit(final_fit, X_all, Y_bool, FINAL_MODEL_SEED)
        cv_futures = {
            (run, fold): executor.submit(cross_validation_fit, *fold_data[fold], run * N_SPLITS + fold)
            for run in range(N_RUNS)
            for fold in range(N_SPLITS)
        }

    # Evaluation: N_RUNS repetitions of the cross validation
    runs = []
    costs = []
    for run in range(N_RUNS):
        predictions = np.zeros(len(Y), dtype=bool)
        missing = 0
        for fold, (train_index, test_index) in enumerate(folds):
            fold_predictions, fold_missing, fold_cost = cv_futures[(run, fold)].result()
            predictions[test_index] = fold_predictions
            missing += fold_missing
            costs.append(fold_cost)

        predicted_labels = np.where(predictions, classes[1], classes[0])
        runs.append({
            "run": run,
            "macro_f1": f1_score(Y, predicted_labels, average="macro"),
            "accuracy": accuracy_score(Y, predicted_labels),
            "missing_outputs": missing,
            "predictions": predicted_labels,
        })

    scores = pd.DataFrame([{k: v for k, v in r.items() if k != "predictions"} for r in runs])
    summary = scores["macro_f1"].describe()

    # Classification report of the run with the median macro F1 (lower median for even N_RUNS)
    median_run = int(scores.sort_values("macro_f1").iloc[(N_RUNS - 1) // 2]["run"])
    classification = classification_report(Y, runs[median_run]["predictions"])

    # Interpretability (final model fit on all of the data)
    program, final_errors, final_cost = final_future.result()

    # Costs
    costs = pd.DataFrame(costs)
    total_costs = pd.concat([costs, pd.DataFrame([final_cost])]).sum()
    features = final_preprocessor.get_feature_names_out()
    inputs = pd.DataFrame({
        "input": [f"input_{i}" for i in range(len(features))],
        "feature": features,
    })

    settings = (
        f"pyshgp {pyshgp.__version__}, runs {N_RUNS}, folds {N_SPLITS}, "
        f"population {POPULATION_SIZE}, generations {MAX_GENERATIONS}, "
        f"simplification steps {SIMPLIFICATION_STEPS}, stacks {sorted(STACKS)}, "
        f"ERC range {ERC_RANGE}, selection lexicase, variation umad, "
        f"run seeds run * {N_SPLITS} + fold, final model seed {FINAL_MODEL_SEED}"
    )

    # Save results
    with open(RESULTS_FILE, "w") as f:
        f.write("Settings: ")
        f.write("\n")
        f.write(settings)
        f.write("\n")
        f.write("Classes: ")
        f.write(str(classes))
        f.write("\n")
        f.write("Programs output True for class: ")
        f.write(str(classes[1]))
        f.write("\n")
        f.write("Macro F1 Over Runs: ")
        f.write("\n")
        f.write(summary.to_string())
        f.write("\n")
        f.write("Per Run Results: ")
        f.write("\n")
        f.write(scores.to_string(index=False))
        f.write("\n")
        f.write(f"Classification Report (run {median_run}, median macro F1): ")
        f.write("\n")
        f.write(str(classification))
        f.write("Final Program (fit on all data): ")
        f.write("\n")
        f.write(program)
        f.write("\n")
        f.write("Final Program Training Errors: ")
        f.write(f"{final_errors} of {len(Y)}")
        f.write("\n")
        f.write("Inputs: ")
        f.write("\n")
        f.write(inputs.to_string(index=False))
        f.write("\n")
        f.write(f"Cost Per Cross Validation Fit ({N_JOBS} fits at a time): ")
        f.write("\n")
        f.write(costs.describe().to_string())
        f.write("\n")
        f.write("Final Fit Cost: ")
        f.write(str(final_cost))
        f.write("\n")
        f.write("Total Cost Over All Fits (cross validation and final): ")
        f.write("\n")
        f.write(total_costs.to_string())
        f.write("\n")
        f.write("Total Wall Time (whole script, seconds): ")
        f.write(f"{time.perf_counter() - script_start:.1f}")
    return


if __name__ == "__main__":
    main()
