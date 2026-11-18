#!/usr/bin/python

# Purpose: To train and test tree-based GP (built with DEAP) on a given dataset
# PreConditions: The first argument to this script is the path to the data file
#   The second argument to this script is the path to the results file (where
#       the results should be stored)
#   The "y values" for the data file MUST be named "labels"
#   deap 1.4.4 is installed
# Notes: This script is responsible for splitting up the train and test data
#        This script is responsible for making sure the data passed into it can
#           be used with tree-based GP. This is done by checking the name
#           of the data file
#        This number of classes MUST be EXACTLY 2
#        Same discriminant as the PushGP script: a program outputs a boolean, and
#           True means the second class in sorted order. Programs are strongly typed
#           trees whose root returns a boolean, built from comparisons (lt, gt),
#           logic (and_, or_, not_, the constants True and False) and if_then_else
#           over arithmetic subtrees. A program's error on each training case is 0 if
#           it is correct and 1 if it is wrong, as in the PushGP script
#        Same selection as the PushGP script: lexicase selection, implemented to
#           match pyshgp 0.1.8's Lexicase selector with its default settings (see
#           lexicase_select). Like pyshgp's genetic algorithm, every generation is
#           fully replaced by children, the best program seen in any generation is
#           kept, and a run stops early if a program gets every training case right
#        DEAP is used instead of gplearn because gplearn has only tournament
#           selection and its programs can only output a number, not a boolean
#        The variation operators differ from PushGP's, because the representations
#           differ: each child is made by subtree crossover of two parents
#           (probability P_CROSSOVER) or subtree mutation of one parent. Children
#           deeper than MAX_DEPTH are replaced by their parent, and initial trees use
#           ramped half-and-half with depths INIT_DEPTH. pyshgp also simplifies its
#           best program after evolution; there is no equivalent step here
#        The arithmetic functions are the same as gplearn's built-in set, with the
#           same protections: div(a, b) returns 1 when |b| <= 0.001, sqrt(a) is
#           sqrt(|a|), log(a) is log(|a|) and returns 0 when |a| <= 0.001, and inv(a)
#           returns 0 when |a| <= 0.001. Read evolved programs with this in mind
#        Population size, generations and the constant range (-3, 3) match the
#           PushGP script
#        Tree-based GP is stochastic, so the 5-fold cross validation is repeated
#           N_RUNS times. The folds are the same as for every other algorithm, only the
#           GP seed changes. Each run's out-of-fold predictions are pooled into one
#           macro F1, the same way cross_val_predict does for the other algorithms
#        The program reported for interpretability comes from one extra fit on all
#           of the data with FINAL_MODEL_SEED
#        Parallelism: the fits (N_RUNS * N_SPLITS cross validation fits plus the
#           final fit) run in N_JOBS parallel processes, one whole fit per process.
#           N_JOBS does not change the results, only the run time. The full reasoning
#           is in the "Parallelism" comment in main()
#        Costs: for every fit, its wall time, the number of generations it ran (fewer
#           than MAX_GENERATIONS if a program got every training case right) and the
#           number of programs it evaluated (POPULATION_SIZE per generation). The
#           results file gets a summary over the cross validation fits, the final fit's
#           cost, the totals over all fits and the whole script's wall time. The sum of
#           the fits' wall times is the total compute time across workers; the whole
#           script's wall time is the time waited. With N_JOBS fits running at once,
#           fits can slow each other down if they share CPU cores, so compare wall times
#           from runs made with the same N_JOBS on the same machine
#        The results file is written only after every run has finished
#        This file must not be named deap.py, or it would be imported in place of
#           the deap package

from deap import gp
from sklearn.base import clone
from sklearn.metrics import f1_score, accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.model_selection import StratifiedKFold
from scipy import sparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import multiprocessing
import operator
import random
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

# Tree-based GP settings (population size, generations and constant range match the
#   PushGP script)
POPULATION_SIZE = 300
MAX_GENERATIONS = 100
CONST_RANGE = (-3.0, 3.0)
P_CROSSOVER = 0.9          # otherwise subtree mutation
INIT_DEPTH = (2, 6)        # ramped half-and-half
MUTATION_DEPTH = (0, 2)    # depth of the new subtree in subtree mutation
MAX_DEPTH = 17             # children deeper than this are replaced by their parent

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

# Primitives. They work on whole columns at once (numpy arrays), so a program is
#   evaluated on every case in one call. The protected ones match gplearn's.
def protected_div(a, b):
    return np.where(np.abs(b) > 0.001, np.divide(a, b), 1.0)


def protected_sqrt(a):
    return np.sqrt(np.abs(a))


def protected_log(a):
    return np.where(np.abs(a) > 0.001, np.log(np.abs(a)), 0.0)


def protected_inv(a):
    return np.where(np.abs(a) > 0.001, np.divide(1.0, a), 0.0)


def if_then_else(condition, a, b):
    return np.where(condition, a, b)


def random_constant() -> float:
    """Ephemeral random constant. Defined at module level so DEAP accepts it being
    registered again for every fit in the same process."""
    return random.uniform(*CONST_RANGE)


def build_primitive_set(n_inputs: int) -> gp.PrimitiveSetTyped:
    """Strongly typed primitive set whose programs return a boolean."""
    pset = gp.PrimitiveSetTyped("MAIN", [float] * n_inputs, bool, prefix="input_")

    # Arithmetic (float, ...) -> float: gplearn's built-in function set
    pset.addPrimitive(np.add, [float, float], float, name="add")
    pset.addPrimitive(np.subtract, [float, float], float, name="sub")
    pset.addPrimitive(np.multiply, [float, float], float, name="mul")
    pset.addPrimitive(protected_div, [float, float], float, name="div")
    pset.addPrimitive(protected_sqrt, [float], float, name="sqrt")
    pset.addPrimitive(protected_log, [float], float, name="log")
    pset.addPrimitive(np.abs, [float], float, name="abs")
    pset.addPrimitive(np.negative, [float], float, name="neg")
    pset.addPrimitive(protected_inv, [float], float, name="inv")
    pset.addPrimitive(np.maximum, [float, float], float, name="max")
    pset.addPrimitive(np.minimum, [float, float], float, name="min")
    pset.addPrimitive(np.sin, [float], float, name="sin")
    pset.addPrimitive(np.cos, [float], float, name="cos")
    pset.addPrimitive(np.tan, [float], float, name="tan")
    pset.addPrimitive(if_then_else, [bool, float, float], float, name="if_then_else")

    # Comparisons (float, float) -> bool
    pset.addPrimitive(np.less, [float, float], bool, name="lt")
    pset.addPrimitive(np.greater, [float, float], bool, name="gt")

    # Logic (bool, ...) -> bool
    pset.addPrimitive(np.logical_and, [bool, bool], bool, name="and_")
    pset.addPrimitive(np.logical_or, [bool, bool], bool, name="or_")
    pset.addPrimitive(np.logical_not, [bool], bool, name="not_")

    # Terminals: the inputs (added by the constructor), random constants, True, False
    pset.addEphemeralConstant("const", random_constant, float)
    pset.addTerminal(True, bool)
    pset.addTerminal(False, bool)
    return pset


def to_dense(matrix) -> np.ndarray:
    """Return a dense float array (one-hot encoding can produce a sparse matrix)."""
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=float)


def predict_booleans(tree, pset, X: np.ndarray) -> np.ndarray:
    """Run a program on every case at once and return its boolean outputs."""
    function = gp.compile(tree, pset)
    with np.errstate(all="ignore"):
        output = function(*X.T)
    return np.broadcast_to(np.asarray(output, dtype=bool), (X.shape[0],))


def lexicase_select(error_groups, group_members):
    """Select one parent with lexicase selection, matching pyshgp 0.1.8's Lexicase
    selector with its default settings (epsilon=False).

    pyshgp keeps one randomly chosen individual per distinct error vector, shuffles
    the training cases, and for each case in turn keeps only the candidates with the
    lowest error on it, until one candidate is left or the cases run out. It then
    returns a random remaining candidate. Here the distinct error vectors
    (error_groups, one row each) and the individuals that share each one
    (group_members) are computed once per generation. Choosing a random surviving
    error vector and then a random individual with that error vector gives the same
    selection probabilities as pyshgp's procedure.
    """
    cases = list(range(error_groups.shape[1]))
    random.shuffle(cases)
    candidates = np.arange(error_groups.shape[0])
    for case in cases:
        if len(candidates) <= 1:
            break
        errors_this_case = error_groups[candidates, case]
        candidates = candidates[errors_this_case == errors_this_case.min()]
    group = random.choice(list(candidates))
    return random.choice(group_members[group])


def fit_tree_gp(X_train: np.ndarray, y_train: np.ndarray, seed: int):
    """Evolve a boolean program with lexicase selection and return the best program
    seen in any generation. DEAP draws all of its randomness from Python's random
    module, as does lexicase_select, so seeding it here, at the start of the fit,
    makes the fit reproducible no matter which process runs it or what ran before it.
    Also returns the fit's cost."""
    start = time.perf_counter()
    random.seed(seed)
    pset = build_primitive_set(X_train.shape[1])
    depth_limit = gp.staticLimit(key=operator.attrgetter("height"), max_value=MAX_DEPTH)
    crossover = depth_limit(gp.cxOnePoint)
    mutate = depth_limit(gp.mutUniform)

    def new_subtree(pset, type_):
        return gp.genFull(pset, MUTATION_DEPTH[0], MUTATION_DEPTH[1], type_)

    population = [gp.PrimitiveTree(gp.genHalfAndHalf(pset, *INIT_DEPTH))
                  for _ in range(POPULATION_SIZE)]
    best_tree, best_error = None, np.inf
    generation = 0
    while True:
        generation += 1

        # Evaluate: 0/1 error on each training case
        errors = np.array([predict_booleans(tree, pset, X_train) != y_train
                           for tree in population], dtype=np.int8)
        total_errors = errors.sum(axis=1)
        best_this_generation = int(np.argmin(total_errors))
        if total_errors[best_this_generation] < best_error:
            best_tree = population[best_this_generation]
            best_error = total_errors[best_this_generation]
            if best_error == 0:
                break
        if generation >= MAX_GENERATIONS:
            break

        # Group individuals by error vector, once per generation
        error_groups, group_index = np.unique(errors, axis=0, return_inverse=True)
        group_members = [[] for _ in range(len(error_groups))]
        for individual, group in enumerate(group_index.ravel()):
            group_members[group].append(population[individual])

        # Replace the whole population with children
        children = []
        for _ in range(POPULATION_SIZE):
            if random.random() < P_CROSSOVER:
                first = gp.PrimitiveTree(lexicase_select(error_groups, group_members))
                second = gp.PrimitiveTree(lexicase_select(error_groups, group_members))
                child, _ = crossover(first, second)
            else:
                parent = gp.PrimitiveTree(lexicase_select(error_groups, group_members))
                child, = mutate(parent, expr=new_subtree, pset=pset)
            children.append(child)
        population = children

    # Every generation evaluated the whole population
    cost = {
        "fit_seconds": time.perf_counter() - start,
        "generations": generation,
        "programs_evaluated": POPULATION_SIZE * generation,
    }
    return best_tree, int(best_error), pset, cost


def cross_validation_fit(X_train, y_train, X_test, seed):
    """One cross validation fit, run in a worker process."""
    tree, _, pset, cost = fit_tree_gp(X_train, y_train, seed)
    return predict_booleans(tree, pset, X_test).copy(), cost


def final_fit(X_all, y_all, seed):
    """The final fit on all of the data, run in a worker process."""
    tree, training_errors, _, cost = fit_tree_gp(X_all, y_all, seed)
    return str(tree), len(tree), tree.height, training_errors, cost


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
        X_train = to_dense(fold_preprocessor.fit_transform(X.iloc[train_index]))
        X_test = to_dense(fold_preprocessor.transform(X.iloc[test_index]))
        fold_data.append((X_train, Y_bool[train_index], X_test))

    final_preprocessor = clone(preprocessor)
    X_all = to_dense(final_preprocessor.fit_transform(X))

    # Parallelism
    #
    # Why whole fits run in parallel:
    #   DEAP has no parallelism of its own; its usual approach is to swap in a
    #   process pool's map to evaluate each generation's programs in parallel. That
    #   would hand work to the workers and collect it again 100 times per fit, and the
    #   other algorithms showed this kind of per-generation parallelism to be slow:
    #   gplearn's per-generation n_jobs gave no reliable speedup on 2 cores. The
    #   N_RUNS * N_SPLITS + 1 fits are fully independent, so running whole fits in
    #   parallel needs no coordination between workers and scales with the number of
    #   cores. This is also the same structure as the PushGP script, so both GP
    #   baselines run the same way.
    #
    # Why the results do not depend on N_JOBS:
    #   Each fit runs whole and serially in a single worker process, and seeds Python's
    #   random module itself at its start (fit_tree_gp). DEAP and lexicase_select draw
    #   all of their randomness from that module, and nothing else in a worker uses it,
    #   so a fit's result depends only on its data and its seed. It does not depend on
    #   which worker runs it, what that worker ran before, or when it finishes. Results
    #   are matched back to their (run, fold) key, never taken in completion order.
    #   Checked: the results file was byte-for-byte identical with N_JOBS = 1 and
    #   N_JOBS = 2.
    #
    # Why the "spawn" start method:
    #   Each worker starts as a fresh Python process, so it inherits no random
    #   generator state or threads from this one. The default start method differs
    #   between platforms and Python versions (on Linux it changed from "fork" to
    #   "forkserver" in Python 3.14), so it is named explicitly to behave the same
    #   everywhere. Because workers are spawned, everything they run
    #   (cross_validation_fit, final_fit, and the primitives) is defined at module
    #   level so it can be pickled, and the data passed to them is plain numpy arrays.
    #   Preprocessing stays in this process: it is deterministic and done once per
    #   fold, not once per fit.
    with ProcessPoolExecutor(max_workers=N_JOBS,
                             mp_context=multiprocessing.get_context("spawn")) as executor:
        final_future = executor.submit(final_fit, X_all, Y_bool, FINAL_MODEL_SEED)
        cv_futures = {
            (run, fold): executor.submit(cross_validation_fit, *fold_data[fold],
                                         run * N_SPLITS + fold)
            for run in range(N_RUNS)
            for fold in range(N_SPLITS)
        }

    # Evaluation: N_RUNS repetitions of the cross validation
    runs = []
    costs = []
    for run in range(N_RUNS):
        predictions = np.zeros(len(Y), dtype=bool)
        for fold, (train_index, test_index) in enumerate(folds):
            fold_predictions, fold_cost = cv_futures[(run, fold)].result()
            predictions[test_index] = fold_predictions
            costs.append(fold_cost)

        predicted_labels = np.where(predictions, classes[1], classes[0])
        runs.append({
            "run": run,
            "macro_f1": f1_score(Y, predicted_labels, average="macro"),
            "accuracy": accuracy_score(Y, predicted_labels),
            "predictions": predicted_labels,
        })

    scores = pd.DataFrame([{k: v for k, v in r.items() if k != "predictions"} for r in runs])
    summary = scores["macro_f1"].describe()

    # Classification report of the run with the median macro F1 (lower median for even N_RUNS)
    median_run = int(scores.sort_values("macro_f1").iloc[(N_RUNS - 1) // 2]["run"])
    classification = classification_report(Y, runs[median_run]["predictions"])

    # Interpretability (final model fit on all of the data)
    program, size, depth, final_errors, final_cost = final_future.result()

    # Costs
    costs = pd.DataFrame(costs)
    total_costs = pd.concat([costs, pd.DataFrame([final_cost])]).sum()
    features = final_preprocessor.get_feature_names_out()
    inputs = pd.DataFrame({
        "input": [f"input_{i}" for i in range(len(features))],
        "feature": features,
    })

    settings = (
        f"deap {version('deap')}, runs {N_RUNS}, folds {N_SPLITS}, "
        f"population {POPULATION_SIZE}, generations {MAX_GENERATIONS}, "
        f"selection lexicase (as in pyshgp 0.1.8), crossover probability {P_CROSSOVER} "
        f"(otherwise subtree mutation, new subtree depth {MUTATION_DEPTH}), "
        f"initial depth {INIT_DEPTH} ramped half-and-half, max depth {MAX_DEPTH}, "
        f"constant range {CONST_RANGE}, "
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
        f.write("Final Program Size and Depth: ")
        f.write(f"{size} nodes, depth {depth}")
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
