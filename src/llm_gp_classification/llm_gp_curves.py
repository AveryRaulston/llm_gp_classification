#!/usr/bin/python

# Purpose: To record how LLM-enhanced GP's training and test performance change over
#          the generations on a given dataset. A copy of llm_gp.py with one run, no
#          final fit, and a per-generation record (see "Per-generation record" below)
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
#        Parallelism: the fits run through a process pool like the other GP scripts,
#           but N_JOBS defaults to 1 because the LLM server, not the CPU, limits the
#           speed. The full reasoning is in the "Parallelism" comment in main()
#        Costs: for every fit, its wall time, the number of generations it ran (fewer
#           than MAX_GENERATIONS if it stopped early; see "Stopping"), the
#           number of programs it evaluated (POPULATION_SIZE per generation), its LLM
#           calls (failed ones included, and counted separately), the prompt and
#           completion tokens of the successful calls (completion tokens include
#           thinking tokens), the time spent waiting for the LLM and the time spent
#           evaluating programs. The LLM figures come from MeteredLLMClient, which
#           wraps chat_many, so every call is counted (initialization and mutation)
#           without changing mutate_group. The results file gets each cross
#           validation fit's cost, the totals over all fits and the whole script's
#           wall time
#        The results file is written only after every run has finished
#        Per-generation record: in every generation of every fold, after the population
#           is evaluated on the training cases, it records
#           - the training macro F1 and accuracy of the generation's best-on-training
#             program (lowest total training error, the program the method keeps)
#           - that program's test macro F1 and accuracy on the fold's test cases
#           - the highest test macro F1 of any program in the population, and that
#             program's test accuracy (an optimistic view: nothing in the method can
#             pick that program, because it never sees the test cases)
#           A case with no valid output is predicted as the training majority class,
#           on training and test cases alike, the same way the test predictions are
#           made after a fit. So the training macro F1 here can differ from the scores
#           in the mutation prompt, which count those cases as wrong
#           The test cases are used only for this record, never for selection or the
#           mutation prompts, so the search is the same as in llm_gp.py
#           A fold that stops early has no rows after that generation, so the mean
#           over folds lists how many folds each generation's mean is over
#        Stopping: a fit stops at the first of
#           - "perfect": a program gets every training case right
#           - "max_generations": MAX_GENERATIONS generations
#           - "plateau": from generation 2 on, the highest train_macro_f1 recorded in
#             any generation so far rises by less than MIN_F1_IMPROVEMENT over the
#             highest before this generation (a generation whose best is lower than
#             an earlier one's counts as no rise). One such generation is enough
#           train_macro_f1 is the per-generation record's (see above), so the rule
#           can also be applied afterwards to a run's recorded rows. Which rule
#           stopped each fit is reported as stopped_by in the cost table
#           The program a fit returns is the best seen in ANY generation, so the cross
#           validation result can differ from the last generation's row
#        Differences from llm_gp.py: N_RUNS = 1 (one 5-fold cross validation), no final
#           fit on all of the data (it has no test cases to record), POPULATION_SIZE
#           and MAX_GENERATIONS set to the LLM-enhanced GP runs' values, and the
#           per-generation record. Running every program on the test cases takes extra
#           time, which is included in fit_seconds and also reported on its own as
#           test_evaluation_seconds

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

# Experiment settings (one run of the same cross validation as the other scripts)
N_RUNS = 1
N_SPLITS = 5
N_JOBS = 1  # fits run at the same time; see "Parallelism" in main()

# Search settings (the LLM-enhanced GP runs' values)
POPULATION_SIZE = 100
MAX_GENERATIONS = 50
MIN_F1_IMPROVEMENT = 0.01  # stop when the best train_macro_f1 so far rises by less (see header)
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
        mutation_choice = random.choice(MUTATION_OPTIONS)
        instruction = mutation_template["operators"][mutation_choice]["instruction"]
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


# Purpose: One generation's row of the per-generation record (see the header)
# Note:    Training predictions come from each program's training errors (0 means
#          correct, 1 means wrong, PENALTY means no valid output), so the programs are
#          not run on the training cases again. Every program is run on the test cases.
#          Ties in test macro F1 go to the program earlier in the population
def generation_record(generation: int, population: Population, best: Individual,
                      Y_train: np.ndarray, test_records: list[dict],
                      Y_test: np.ndarray, majority: int) -> dict:
    def predictions_from_outputs(outputs: list[int | None]) -> np.ndarray:
        return np.array([output if output is not None else majority for output in outputs])

    errors = best["errors"]
    train_predictions = np.where(errors == 0, Y_train,
                                 np.where(errors == 1, 1 - Y_train, majority))

    test_predictions = [predictions_from_outputs(run_program(i["genome"], test_records))
                        for i in population]
    test_macro_f1 = [f1_score(Y_test, p, average="macro", zero_division=0)
                     for p in test_predictions]
    best_index = next(k for k, i in enumerate(population) if i is best)
    top_index = int(np.argmax(test_macro_f1))

    return {
        "generation": generation,
        "train_macro_f1": f1_score(Y_train, train_predictions, average="macro",
                                   zero_division=0),
        "train_accuracy": accuracy_score(Y_train, train_predictions),
        "test_macro_f1": test_macro_f1[best_index],
        "test_accuracy": accuracy_score(Y_test, test_predictions[best_index]),
        "best_test_macro_f1": test_macro_f1[top_index],
        "best_test_accuracy": accuracy_score(Y_test, test_predictions[top_index]),
    }


# Purpose: Evolves a program and returns the best one seen in any generation, the
#          fit's cost, the LLM's model name and the per-generation record
# Note:    Same scheme as the PushGP and tree-based GP scripts: the whole population
#          is replaced by children every generation, and the run stops early if a
#          program gets every training case right. It also stops when the training
#          macro F1 plateaus (see "Stopping" in the header). The test cases are only
#          used for the per-generation record
async def fit_llm_gp(records: list[dict], Y: np.ndarray, seed: int,
                     test_records: list[dict], Y_test: np.ndarray, majority: int):
    start = time.perf_counter()
    evaluation_seconds = 0.0
    test_evaluation_seconds = 0.0
    history = []
    best_train_macro_f1 = None  # highest train_macro_f1 recorded before this generation
    stopped_by = "max_generations"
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
        generation += 1
        evaluation_start = time.perf_counter()
        evaluate_population(population, records, Y)
        evaluation_seconds += time.perf_counter() - evaluation_start

        best_this_generation = min(population, key=lambda i: i["total_error"])

        test_start = time.perf_counter()
        history.append(generation_record(generation, population, best_this_generation,
                                         Y, test_records, Y_test, majority))
        test_evaluation_seconds += time.perf_counter() - test_start

        if best is None or best_this_generation["total_error"] < best["total_error"]:
            best = best_this_generation
            if best["total_error"] == 0:
                stopped_by = "perfect"
                break
        if generation >= MAX_GENERATIONS:
            stopped_by = "max_generations"
            break

        # Plateau: the highest train_macro_f1 so far rose by less than
        #   MIN_F1_IMPROVEMENT this generation (a drop counts as no rise)
        train_macro_f1 = history[-1]["train_macro_f1"]
        if best_train_macro_f1 is not None:
            rise = max(train_macro_f1 - best_train_macro_f1, 0.0)
            if rise < MIN_F1_IMPROVEMENT:
                stopped_by = "plateau"
                break
        best_train_macro_f1 = (train_macro_f1 if best_train_macro_f1 is None
                               else max(best_train_macro_f1, train_macro_f1))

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
        "test_evaluation_seconds": test_evaluation_seconds,
        "stopped_by": stopped_by,
    }
    return best, cost, client.model, history


# Purpose: One cross validation fit, run in a worker process
def cross_validation_fit(train_records, Y_train, test_records, Y_test, majority, seed):
    best, cost, model, history = asyncio.run(
        fit_llm_gp(train_records, Y_train, seed, test_records, Y_test, majority))
    outputs = run_program(best["genome"], test_records)
    missing = sum(output is None for output in outputs)
    predictions = np.array([output if output is not None else majority for output in outputs])
    return predictions, missing, cost, model, history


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
        Y_test = Y_int[test_index]
        majority = int(Y_train.mean() > 0.5)
        fold_data.append((train_records, Y_train, test_records, Y_test, majority))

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
    #   back to their fold, never taken in completion order. Unlike the other
    #   scripts, the results cannot be reproduced from the seeds, because the seeds do
    #   not control the LLM's sampling.
    #
    # Why the "spawn" start method:
    #   Each worker starts as a fresh Python process, so it inherits no random generator
    #   state, threads or event loop from this one (each fit creates its own LLMClient
    #   and runs its own event loop). The default start method differs between
    #   platforms and Python versions (on Linux it changed from "fork" to "forkserver"
    #   in Python 3.14), so it is named explicitly to behave the same everywhere.
    #   Because workers are spawned, everything they run (cross_validation_fit) is
    #   defined at module level so it can be pickled, and the data passed to them is
    #   plain lists of dicts and numpy arrays.
    with ProcessPoolExecutor(max_workers=N_JOBS,
                             mp_context=multiprocessing.get_context("spawn")) as executor:
        cv_futures = {
            (run, fold): executor.submit(cross_validation_fit, *fold_data[fold],
                                         run * N_SPLITS + fold)
            for run in range(N_RUNS)
            for fold in range(N_SPLITS)
        }

    # Evaluation: one cross validation (N_RUNS = 1), with the best program seen in each
    #   fold predicting that fold's test cases
    predictions = np.zeros(len(Y), dtype=int)
    missing = 0
    costs = []
    histories = []
    for fold, (train_index, test_index) in enumerate(folds):
        fold_predictions, fold_missing, fold_cost, model, history = cv_futures[(0, fold)].result()
        predictions[test_index] = fold_predictions
        missing += fold_missing
        costs.append({"fold": fold, **fold_cost})
        histories.append(pd.DataFrame(history).assign(fold=fold))

    predicted_labels = np.where(predictions == 1, classes[1], classes[0])
    classification = classification_report(Y, predicted_labels)
    result = (
        f"macro F1 {f1_score(Y, predicted_labels, average='macro'):.4f}, "
        f"accuracy {accuracy_score(Y, predicted_labels):.4f}, "
        f"test cases with no valid output {missing}"
    )

    # Per-generation record: each fold's rows, and the mean over the folds that
    #   reached each generation
    generations = pd.concat(histories, ignore_index=True)
    metric_columns = [c for c in generations.columns if c not in ("generation", "fold")]
    mean_over_folds = generations.groupby("generation")[metric_columns].mean()
    mean_over_folds.insert(0, "folds", generations.groupby("generation").size())

    # Costs
    costs = pd.DataFrame(costs)
    total_costs = costs.drop(columns=["fold", "stopped_by"]).sum()

    settings = (
        f"model {model}, runs {N_RUNS}, folds {N_SPLITS}, population {POPULATION_SIZE}, "
        f"generations {MAX_GENERATIONS} (or until the best train_macro_f1 so far rises by "
        f"less than {MIN_F1_IMPROVEMENT} in a generation), selection lexicase (as in pyshgp 0.1.8), "
        f"variation one LLM mutation per child, mutation options {MUTATION_OPTIONS}, "
        f"penalty {PENALTY}, fold seeds run * {N_SPLITS} + fold "
        f"(the seeds do not control the LLM's sampling), no final fit"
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
        f.write("Cross Validation Result (best program seen in each fold, pooled over folds): ")
        f.write("\n")
        f.write(result)
        f.write("\n")
        f.write("Classification Report: ")
        f.write("\n")
        f.write(str(classification))
        f.write("Per Generation Record: train_* and test_* are the generation's "
                "best-on-training program; best_test_* is the population's highest test "
                "macro F1 and that program's test accuracy")
        f.write("\n")
        f.write("Mean Over Folds: ")
        f.write("\n")
        f.write(mean_over_folds.to_string(float_format="{:.4f}".format))
        f.write("\n")
        for fold in range(N_SPLITS):
            f.write(f"Fold {fold}: ")
            f.write("\n")
            rows = generations[generations["fold"] == fold].drop(columns="fold")
            f.write(rows.to_string(index=False, float_format="{:.4f}".format))
            f.write("\n")
        f.write(f"Cost Per Cross Validation Fit ({N_JOBS} fits at a time): ")
        f.write("\n")
        f.write(costs.to_string(index=False))
        f.write("\n")
        f.write("Total Cost Over All Fits: ")
        f.write("\n")
        f.write(total_costs.to_string())
        f.write("\n")
        f.write("Total Wall Time (whole script, seconds): ")
        f.write(f"{time.perf_counter() - script_start:.1f}")
    return


if __name__ == "__main__":
    main()
