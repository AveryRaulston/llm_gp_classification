#!/usr/bin/python

# Purpose: To train and test LLM-enhanced GP on a given dataset
# PreConditions: The first argument to this script is the path to the data file
#   The second argument to this script is the path to the results file (where
#       the results should be stored)
#   The "y values" for the data file MUST be named "labels"
#   The data file's basename MUST be a key in PROMPT_FILES
#   llm_client.py (LLMClient, extract_code) is in the same directory, and the LLM
#       server it connects to is running
# Notes: This script is responsible for splitting up the train and test data
#        This number of classes MUST be EXACTLY 2. An evolved program's main() takes
#           a dict of feature name -> value and returns the class as an integer:
#           1 for the second class in sorted order and 0 for the first. The
#           initialization prompts must use the same coding
#        Programs see the features exactly as they are in the data file (no scaling
#           or encoding), so the prompts can describe them by name and type
#        Same selection as the PushGP and tree-based GP scripts: lexicase selection on
#           each training case's error, implemented to match pyshgp 0.1.8's Lexicase
#           selector with its default settings (see lexicase_select). A program's error
#           on a case is 0 if it is correct, 1 if it is wrong, and PENALTY if it gives
#           no valid output for that case (main() raises an exception or returns
#           something other than 0 or 1, or the program has no main()). This matches
#           pyshgp, which gives PENALTY to a case where a program leaves no output
#        Same generational scheme as the PushGP and tree-based GP scripts: every
#           generation is fully replaced by children, each child is one LLM mutation of
#           one lexicase-selected parent, the best program seen in any generation is
#           kept, and a run stops early if a program gets every training case right.
#           The earlier survivor selection (parents competing with their mutants) is
#           removed, because the other GP scripts have no equivalent
#        Same hyperparameters as the PushGP and tree-based GP scripts: population size,
#           generations, runs, folds and seeds. A fit makes up to
#           POPULATION_SIZE * MAX_GENERATIONS LLM calls (the initial population, then
#           one mutation per child in every later generation)
#        The mutation prompt still shows the parent's training macro F1 and per-class
#           F1 (scores), with invalid outputs counted as wrong. Selection does not use
#           these scores, only the error on each case
#        LLM-enhanced GP is stochastic, so the 5-fold cross validation is repeated
#           N_RUNS times. The folds are the same as for every other algorithm. Each
#           run's out-of-fold predictions are pooled into one macro F1, the same way
#           cross_val_predict does for the other algorithms
#        Each fit seeds Python's random module (the lexicase case order and parent
#           choice, and the mutation operator choice), but that seed does not control
#           the LLM's sampling, so unlike the other scripts the results cannot be
#           reproduced from the seeds
#        If the best program gives no valid output for a test case, that case is
#           predicted as the majority class of the training data, and the number of
#           such cases is reported
#        The program reported for interpretability comes from one extra fit on all of
#           the data with FINAL_MODEL_SEED
#        Parallelism: the fits run through a process pool like the other GP scripts,
#           but N_JOBS defaults to 1 because the LLM server, not the CPU, limits the
#           speed. The full reasoning is in the "Parallelism" comment in main()
#        Costs: for every fit, its wall time, the number of generations it ran (fewer
#           than MAX_GENERATIONS if a program got every training case right), the
#           number of programs it evaluated (POPULATION_SIZE per generation), its LLM
#           calls (failed ones included, and counted separately), the prompt and
#           completion tokens of the successful calls (completion tokens include
#           thinking tokens), the time spent waiting for the LLM and the time spent
#           evaluating programs. The LLM figures come from MeteredLLMClient, which
#           wraps chat_many, so every call is counted (initialization and mutation)
#           without changing mutate_group. The results file gets a summary over the
#           cross validation fits, the final fit's cost, the totals over all fits and
#           the whole script's wall time
#        The results file is written only after every run has finished
#        Per-generation training record: in every generation of every fit (cross
#           validation and final), after the population is evaluated, it records the
#           training macro F1 and accuracy of the individual with the highest training
#           macro F1 (ties go to the one earlier in the population). A training case
#           with no valid output counts as wrong, as in the macro F1 already stored on
#           each individual and shown in the mutation prompt. This individual is not
#           necessarily the one the fit keeps, which has the lowest total error. Only
#           training cases are used, so the search and the test predictions are
#           unchanged. The results file gets the mean over the cross validation fits
#           for each generation (with how many fits reached it, since a fit can stop
#           early) and every fit's rows

import pandas as pd
import numpy as np
from llm_client import LLMClient, extract_code
from sklearn.metrics import f1_score, accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold
from concurrent.futures import ProcessPoolExecutor

import asyncio
import multiprocessing
import os
import sys
import time
import tomllib
import random
import ast
from string import Template
from typing import TypedDict

DATA_FILE = sys.argv[1]
RESULTS_FILE = sys.argv[2]

# Prompt files for each dataset, so the script takes the same two arguments as the
#   other algorithms and can be run by run_classification.nu. Paths are relative to
#   the directory the script is run from
PROMPT_FILES = {
        'breast_cancer.csv': {
            "initialization_system": "../../prompts/system/initialization.txt",
            "mutation_system": "../../prompts/system/mutation.txt",
            "initialization_user": "../../prompts/user/breast_cancer_initialization.txt",
            "mutation_user": "../../prompts/user/breast_cancer_mutation.toml",
        },
        'dataset_31_credit-g.csv': {
            "initialization_system": "../../prompts/system/initialization.txt",
            "mutation_system": "../../prompts/system/mutation.txt",
            "initialization_user": "../../prompts/user/dataset_31_credit-g_initialization.txt",
            "mutation_user": "../../prompts/user/dataset_31_credit-g_mutation.toml",
        },
        'dataset_37_diabetes.csv': {
            "initialization_system": "../../prompts/system/initialization.txt",
            "mutation_system": "../../prompts/system/mutation.txt",
            "initialization_user": "../../prompts/user/dataset_37_diabetes_initialization.txt",
            "mutation_user": "../../prompts/user/dataset_37_diabetes_mutation.toml",
        },
        'dataset_53_heart-statlog.csv': {
            "initialization_system": "../../prompts/system/initialization.txt",
            "mutation_system": "../../prompts/system/mutation.txt",
            "initialization_user": "../../prompts/user/dataset_53_heart-statlog_initialization.txt",
            "mutation_user": "../../prompts/user/dataset_53_heart-statlog_mutation.toml",
        },
        'liver.csv': {
            "initialization_system": "../../prompts/system/initialization.txt",
            "mutation_system": "../../prompts/system/mutation.txt",
            "initialization_user": "../../prompts/user/liver_initialization.txt",
            "mutation_user": "../../prompts/user/liver_mutation.toml",
        },
        'vehicle.csv': {
            "initialization_system": "../../prompts/system/initialization.txt",
            "mutation_system": "../../prompts/system/mutation.txt",
            "initialization_user": "../../prompts/user/vehicle_initialization.txt",
            "mutation_user": "../../prompts/user/vehicle_mutation.toml",
        },
        }

if os.path.basename(DATA_FILE) not in PROMPT_FILES:
    sys.exit(f"{os.path.basename(DATA_FILE)}: no entry in PROMPT_FILES")

INITIALIZATION_SYSTEM_PROMPT_FILE = PROMPT_FILES[os.path.basename(DATA_FILE)]["initialization_system"]
INITIALIZATION_USER_PROMPT_FILE = PROMPT_FILES[os.path.basename(DATA_FILE)]["initialization_user"]
MUTATION_SYSTEM_PROMPT_FILE = PROMPT_FILES[os.path.basename(DATA_FILE)]["mutation_system"]
MUTATION_USER_PROMPT_FILE = PROMPT_FILES[os.path.basename(DATA_FILE)]["mutation_user"]

# Experiment settings (same as the PushGP and tree-based GP scripts)
N_RUNS = 3
N_SPLITS = 2
FINAL_MODEL_SEED = 42
N_JOBS = 1  # fits run at the same time; see "Parallelism" in main()

# Search settings 
POPULATION_SIZE = 100
MAX_GENERATIONS = 15

PENALTY = 1e6  # error on a case with no valid output (pyshgp's default penalty)
MUTATION_OPTIONS = [
    "tweak_constants",
    "modify_helper",
    "replace_helper",
    "add_helper",
    "remove_helper",
    "modify_main",
]


class Individual(TypedDict):
    genome: str | None
    fitness: float                # training macro F1, shown in the mutation prompt
    scores: dict[str, float]      # training scores, shown in the mutation prompt
    errors: np.ndarray | None     # error on each training case, used by selection
    total_error: float


Population = list[Individual]


# Purpose: An LLMClient that also counts the cost of every chat_many call
# Note:    chat_many is the only way this script reaches the LLM (initialization and
#          mutate_group both use it), so counting here covers every call without
#          changing mutate_group. A failed request comes back as an Exception: it is
#          counted as a call and a failed call, with no tokens
class MeteredLLMClient(LLMClient):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = 0
        self.failed_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.seconds = 0.0

    async def chat_many(self, batch, **kwargs):
        start = time.perf_counter()
        responses = await super().chat_many(batch, **kwargs)
        self.seconds += time.perf_counter() - start
        self.calls += len(batch)
        for response in responses:
            if isinstance(response, dict):
                self.prompt_tokens += response["prompt_tokens"] or 0
                self.completion_tokens += response["completion_tokens"] or 0
            else:
                self.failed_calls += 1
        return responses


# Purpose: initialises a single individual, defaults to a fitness of 0 and no errors
def initialize_individual(
    genome: str | None,
    fitness: float = 0,
    scores: dict[str, float] | None = None
) -> Individual:
    if scores is None:
        scores = {"macro_f1": 0, "class_0_f1": 0, "class_1_f1": 0}
    return {"genome": genome, "fitness": fitness, "scores": scores,
            "errors": None, "total_error": np.inf}

# Purpose: pulls the program out of each chat_many result.
# Note:    chat_many returns a failed request as its exception, not a record, so
#          those become None, the same as a reply with no valid code block.
def response_genomes(responses: list) -> list[str | None]:
    return [extract_code(r["text"]) if isinstance(r, dict) else None for r in responses]

async def initialize_population(
    client: LLMClient, initialization_message: list[dict]
) -> Population:
    initialization_messages = [initialization_message] * POPULATION_SIZE

    # init population
    responses = await client.chat_many(initialization_messages)
    genomes = response_genomes(responses)
    population = [initialize_individual(genome, 0) for genome in genomes]
    return population


# Purpose: Runs a program's main() on every case
# Note:    Returns the output for each case, or None where the program gives no valid
#          output (main() raises an exception or returns something other than 0 or 1).
#          If the program is missing, does not compile or has no main(), every case is
#          None. Each case gets its own copy of the record, so a program that modifies
#          its input cannot affect later cases
def run_program(genome: str | None, records: list[dict]) -> list[int | None]:
    if not genome:
        return [None] * len(records)

    namespace = {}
    try:
        exec(
            compile(genome, "<individual>", "exec"), namespace
        )  # defines functions; calls nothing yet
        f = namespace["main"]
    except (Exception, SystemExit):
        return [None] * len(records)

    outputs = []
    for record in records:
        try:
            output = f(dict(record))
        except (Exception, SystemExit):
            output = None
        is_class = isinstance(output, (int, np.integer)) and output in (0, 1)
        outputs.append(int(output) if is_class else None)
    return outputs


# Purpose: Evaluates an individual.
# Note:    Modifies individual, does not return a new one
def evaluate_individual(individual: Individual, records: list[dict], Y: np.ndarray) -> None:
    outputs = run_program(individual["genome"], records)
    valid = np.array([output is not None for output in outputs])
    predictions = np.array([output if output is not None else -1 for output in outputs])

    # Error on each case, used by selection
    errors = np.where(valid, (predictions != Y).astype(float), PENALTY)
    individual["errors"] = errors
    individual["total_error"] = float(errors.sum())

    # Scores for the mutation prompt, with invalid outputs counted as wrong
    scored = np.where(valid, predictions, 1 - Y)
    fitness = f1_score(Y, scored, average="macro", zero_division=0)
    individual["fitness"] = fitness
    individual["scores"]["macro_f1"] = fitness
    individual["scores"]["class_0_f1"] = f1_score(Y, scored, pos_label=0, average="binary", zero_division=0)
    individual["scores"]["class_1_f1"] = f1_score(Y, scored, pos_label=1, average="binary", zero_division=0)


# Purpose: Evaluates a population.
# Note:    Modifies pop in place
def evaluate_population(pop: Population, records: list[dict], Y: np.ndarray) -> None:
    for i in pop:
        evaluate_individual(i, records, Y)


# Purpose: Groups a population by error vector, once per generation, for lexicase_select
# Note:    Returns the distinct error vectors (one row each) and, for each one, the
#          individuals that share it
def group_by_error_vector(pop: Population):
    errors = np.array([i["errors"] for i in pop])
    error_groups, group_index = np.unique(errors, axis=0, return_inverse=True)
    group_members = [[] for _ in range(len(error_groups))]
    for individual, group in zip(pop, group_index.ravel()):
        group_members[group].append(individual)
    return error_groups, group_members


# Purpose: Selects one parent with lexicase selection, matching pyshgp 0.1.8's Lexicase
#          selector with its default settings (epsilon=False), as in the tree-based GP
#          script
# Note:    pyshgp keeps one randomly chosen individual per distinct error vector,
#          shuffles the training cases, and for each case in turn keeps only the
#          candidates with the lowest error on it, until one candidate is left or the
#          cases run out. It then returns a random remaining candidate. Choosing a
#          random surviving error vector and then a random individual with that error
#          vector gives the same selection probabilities
def lexicase_select(error_groups: np.ndarray, group_members: list[Population]) -> Individual:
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


# Purpose: Selects the parents of the next generation, one per child
def parent_selection(pop: Population) -> Population:
    error_groups, group_members = group_by_error_vector(pop)
    return [lexicase_select(error_groups, group_members) for _ in range(POPULATION_SIZE)]


# Purpose: mutates a population, returning a new population of mutants
async def mutate_group(parents: Population, client: LLMClient) -> Population:
    def make_prompt(individual: Individual, mutation_template: dict) -> str:
        operators = mutation_template["operators"]
        helpers = helper_names(individual["genome"])
        # An operator whose instruction names a helper ($helper) needs the parent
        # to have at least one; otherwise every operator is available.
        usable = [
            op
            for op in MUTATION_OPTIONS
            if helpers or "helper" not in Template(operators[op]["instruction"]).get_identifiers()
        ]
        mutation_choice = random.choice(usable)
        # Fill $helper first. substitute ignores the argument when the
        # instruction doesn't use it.
        instruction = Template(operators[mutation_choice]["instruction"]).substitute(
            helper=random.choice(helpers) if helpers else ""
        )
        parts = [
            mutation_template["task"]["text"],
            mutation_template["parent_program"]["text"],
            mutation_template["parent_performance"]["text"],
            mutation_template["mutation"]["text"],
            mutation_template["final_line"]["text"],
        ]

        user_prompt = Template("\n\n".join(parts)).substitute(
            program=individual["genome"],
            macro_f1=f"{individual['scores']['macro_f1']:.3f}",
            class_0_f1=f"{individual['scores']['class_0_f1']:.3f}",
            class_1_f1=f"{individual['scores']['class_1_f1']:.3f}",
            mutation_instruction=instruction,
        )
        return user_prompt

    # Purpose: names of the helper functions in a genome (top-level functions other
    #          than main), in the order they're defined. Empty if there is no genome.
    # Note:    extract_code already rejects code that doesn't parse, so ast.parse
    #          can't fail on a genome that isn't None.
    def helper_names(genome: str | None) -> list[str]:
        if genome is None:
            return []
        tree = ast.parse(genome)
        return [
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name != "main"
        ]

    with open(MUTATION_USER_PROMPT_FILE, "rb") as f:
        mutation_template = tomllib.load(f)

    with open(MUTATION_SYSTEM_PROMPT_FILE, "r") as f:
        system_prompt = f.read()

    mutation_prompts = [
        client.build_message(system_prompt, make_prompt(i, mutation_template))
        for i in parents
    ]
    responses = await client.chat_many(mutation_prompts)
    genomes = [extract_code(response["text"]) for response in responses]  # type: ignore
    mutants = [initialize_individual(genome, 0) for genome in genomes]  # type: ignore

    return mutants


# Purpose: Evolves a program and returns the best one seen in any generation, the
#          fit's cost, the LLM's model name and the per-generation training record
# Note:    Same scheme as the PushGP and tree-based GP scripts: the whole population
#          is replaced by children every generation, and the run stops early if a
#          program gets every training case right
async def fit_llm_gp(records: list[dict], Y: np.ndarray, seed: int):
    start = time.perf_counter()
    evaluation_seconds = 0.0
    history = []
    random.seed(seed)
    client = MeteredLLMClient()
    with open(INITIALIZATION_SYSTEM_PROMPT_FILE, "r") as f:
        init_system_prompt = f.read()

    with open(INITIALIZATION_USER_PROMPT_FILE, "r") as f:
        init_user_prompt = f.read()

    initialization_message = client.build_message(init_system_prompt, init_user_prompt)
    population = await initialize_population(client, initialization_message)

    best = None
    generation = 0
    while True:
        print(f"generation: {generation}")
        generation += 1
        evaluation_start = time.perf_counter()
        evaluate_population(population, records, Y)
        evaluation_seconds += time.perf_counter() - evaluation_start

        # Per-generation training record (see the header): errors are 0 if correct,
        #   1 if wrong and PENALTY with no valid output, so accuracy counts only 0s
        top_f1 = max(population, key=lambda i: i["fitness"])
        history.append({
            "generation": generation,
            "train_macro_f1": top_f1["fitness"],
            "train_accuracy": float((top_f1["errors"] == 0).mean()),
        })

        best_this_generation = min(population, key=lambda i: i["total_error"])
        if best is None or best_this_generation["total_error"] < best["total_error"]:
            best = best_this_generation
            if best["total_error"] == 0:
                break
        if generation >= MAX_GENERATIONS:
            break

        parents = parent_selection(population)
        population = await mutate_group(parents, client)

    # Every generation evaluated the whole population
    cost = {
        "fit_seconds": time.perf_counter() - start,
        "generations": generation,
        "programs_evaluated": POPULATION_SIZE * generation,
        "llm_calls": client.calls,
        "failed_llm_calls": client.failed_calls,
        "prompt_tokens": client.prompt_tokens,
        "completion_tokens": client.completion_tokens,
        "llm_seconds": client.seconds,
        "evaluation_seconds": evaluation_seconds,
    }
    return best, cost, client.model, history


# Purpose: One cross validation fit, run in a worker process
def cross_validation_fit(train_records, Y_train, test_records, majority, seed):
    best, cost, _, history = asyncio.run(fit_llm_gp(train_records, Y_train, seed))
    outputs = run_program(best["genome"], test_records)
    missing = sum(output is None for output in outputs)
    predictions = np.array([output if output is not None else majority for output in outputs])
    return predictions, missing, cost, history


# Purpose: The final fit on all of the data, run in a worker process
def final_fit(records, Y, seed):
    best, cost, model, history = asyncio.run(fit_llm_gp(records, Y, seed))
    wrong = int((best["errors"] == 1).sum())
    missing = int((best["errors"] == PENALTY).sum())
    return best["genome"], wrong, missing, cost, model, history


def main() -> None:
    script_start = time.perf_counter()
    data = pd.read_csv(DATA_FILE)

    X = data.drop("labels", axis=1)
    Y = data["labels"]

    classes = np.unique(Y)
    if len(classes) != 2:
        sys.exit(f"{os.path.basename(DATA_FILE)}: expected 2 classes, found {len(classes)}")
    Y_int = (Y == classes[1]).to_numpy().astype(int)

    # Same folds as every other algorithm
    cross_validation = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    folds = list(cross_validation.split(X, Y))

    # Each case as a dict of feature name -> value, prepared once per fold
    fold_data = []
    for train_index, test_index in folds:
        train_records = X.iloc[train_index].to_dict("records")
        test_records = X.iloc[test_index].to_dict("records")
        Y_train = Y_int[train_index]
        majority = int(Y_train.mean() > 0.5)
        fold_data.append((train_records, Y_train, test_records, majority))

    all_records = X.to_dict("records")

    # Parallelism
    #
    # Why N_JOBS defaults to 1:
    #   Here the speed is limited by the LLM server, not by this machine's CPU. Each
    #   generation of a fit already sends POPULATION_SIZE mutation requests at once
    #   (chat_many), and the server answers them in batches. Running several fits at
    #   the same time puts more requests in flight, which only helps while the server
    #   has spare capacity, and too many at once can make requests time out. So fits
    #   run one after another by default; raise N_JOBS if the server has spare capacity.
    #
    # Why the fits still go through a process pool:
    #   It is the same structure as the PushGP and tree-based GP scripts, so N_JOBS can
    #   be raised without other changes. Each fit runs whole in one worker process and
    #   seeds Python's random module at its start (fit_llm_gp), and results are matched
    #   back to their (run, fold) key, never taken in completion order. Unlike the other
    #   scripts, the results cannot be reproduced from the seeds, because the seeds do
    #   not control the LLM's sampling.
    #
    # Why the "spawn" start method:
    #   Each worker starts as a fresh Python process, so it inherits no random generator
    #   state, threads or event loop from this one (each fit creates its own LLMClient
    #   and runs its own event loop). The default start method differs between
    #   platforms and Python versions (on Linux it changed from "fork" to "forkserver"
    #   in Python 3.14), so it is named explicitly to behave the same everywhere.
    #   Because workers are spawned, everything they run (cross_validation_fit,
    #   final_fit) is defined at module level so it can be pickled, and the data passed
    #   to them is plain lists of dicts and numpy arrays.
    with ProcessPoolExecutor(max_workers=N_JOBS,
                             mp_context=multiprocessing.get_context("spawn")) as executor:
        final_future = executor.submit(final_fit, all_records, Y_int, FINAL_MODEL_SEED)
        cv_futures = {
            (run, fold): executor.submit(cross_validation_fit, *fold_data[fold],
                                         run * N_SPLITS + fold)
            for run in range(N_RUNS)
            for fold in range(N_SPLITS)
        }

    # Evaluation: N_RUNS repetitions of the cross validation
    runs = []
    costs = []
    histories = []
    for run in range(N_RUNS):
        predictions = np.zeros(len(Y), dtype=int)
        missing = 0
        for fold, (train_index, test_index) in enumerate(folds):
            fold_predictions, fold_missing, fold_cost, fold_history = cv_futures[(run, fold)].result()
            predictions[test_index] = fold_predictions
            missing += fold_missing
            costs.append(fold_cost)
            histories.append(pd.DataFrame(fold_history).assign(run=run, fold=fold))

        predicted_labels = np.where(predictions == 1, classes[1], classes[0])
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
    program, final_wrong, final_missing, final_cost, model, final_history = final_future.result()

    # Per-generation training record: the mean over the cross validation fits that
    #   reached each generation, and every fit's rows (the final fit's as run "final")
    generations = pd.concat(histories, ignore_index=True)
    mean_over_fits = generations.groupby("generation")[["train_macro_f1", "train_accuracy"]].mean()
    mean_over_fits.insert(0, "fits", generations.groupby("generation").size())
    every_fit = pd.concat(
        [generations, pd.DataFrame(final_history).assign(run="final", fold="all")],
        ignore_index=True,
    )[["run", "fold", "generation", "train_macro_f1", "train_accuracy"]]

    # Costs
    costs = pd.DataFrame(costs)
    total_costs = pd.concat([costs, pd.DataFrame([final_cost])]).sum()

    settings = (
        f"model {model}, runs {N_RUNS}, folds {N_SPLITS}, population {POPULATION_SIZE}, "
        f"generations {MAX_GENERATIONS}, selection lexicase (as in pyshgp 0.1.8), "
        f"variation one LLM mutation per child, mutation options {MUTATION_OPTIONS}, "
        f"penalty {PENALTY}, run seeds run * {N_SPLITS} + fold, "
        f"final model seed {FINAL_MODEL_SEED} (the seeds do not control the LLM's sampling)"
    )

    # Save results
    with open(RESULTS_FILE, "w") as f:
        f.write("Settings: ")
        f.write("\n")
        f.write(settings)
        f.write("\n")
        f.write("Prompt Files: ")
        f.write("\n")
        f.write(str(PROMPT_FILES[os.path.basename(DATA_FILE)]))
        f.write("\n")
        f.write("Classes: ")
        f.write(str(classes))
        f.write("\n")
        f.write("Programs return 1 for class: ")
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
        f.write(str(program))
        f.write("\n")
        f.write("Final Program Training Errors: ")
        f.write(f"{final_wrong} wrong and {final_missing} with no valid output, of {len(Y)}")
        f.write("\n")
        f.write("Per Generation Training Record (individual with the highest training "
                "macro F1; no valid output counted as wrong): ")
        f.write("\n")
        f.write("Mean Over Cross Validation Fits: ")
        f.write("\n")
        f.write(mean_over_fits.to_string(float_format="{:.4f}".format))
        f.write("\n")
        f.write("Every Fit (run final is the final fit on all data): ")
        f.write("\n")
        f.write(every_fit.to_string(index=False, float_format="{:.4f}".format))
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
