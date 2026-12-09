#!/usr/bin/python

# Purpose: To estimate how long llm_gp_curves.py will take on a given dataset, by timing
#          one real generation against the running LLM server
# PreConditions: The first argument to this script is the path to the data file (the same
#       file llm_gp_curves.py would be given; its basename MUST be a key in PROMPT_FILES)
#   llm_gp_curves.py and llm_client.py are in the same directory as this script (or
#       --script gives the path to llm_gp_curves.py), and the LLM server is running
# Notes: Settings (POPULATION_SIZE, MAX_GENERATIONS, N_RUNS, N_SPLITS, N_JOBS), prompts and
#           functions are imported from llm_gp_curves.py itself, so the estimate follows
#           whatever that script is set to
#        It sends one initialization batch and one mutation batch, each of --sample
#           requests (default POPULATION_SIZE, exactly one generation), through the same
#           client, prompts and mutate_group as llm_gp_curves.py. Keep the default if you
#           can: the server answers requests in batches, so a smaller sample scaled up is
#           less accurate
#        It also times evaluating the sample on fold 0's training cases and recording it
#           on fold 0's test cases, the per-generation work besides the LLM
#        --concurrency MUST match what llm_gp_curves.py uses (LLMClient's max_concurrency).
#           By default both use LLMClient's default
#        The estimate is an upper bound on generations (no fold stopping early), assumes
#           N_JOBS = 1 (fits one after another), and assumes later generations take as
#           long as the first mutation generation. Mutation prompts include the parent
#           program, so they can grow as programs grow; treat it as a rough estimate
#        Nothing is written to disk; the estimate is printed

import argparse
import asyncio
import importlib.util
import math
import os
import random
import sys
import time

import pandas as pd
from sklearn.model_selection import StratifiedKFold


def load_curves_script(script_path: str, data_file: str):
    # llm_gp_curves.py reads its two arguments when imported, so give it the data file and
    #   a results path it will never write to (main() is not run)
    sys.argv = [script_path, data_file, os.devnull]
    # Its "from llm_client import ..." looks in its own directory, as when it is run
    sys.path.insert(0, os.path.dirname(os.path.abspath(script_path)))
    spec = importlib.util.spec_from_file_location("llm_gp_curves", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def format_duration(seconds: float) -> str:
    hours, rest = divmod(int(round(seconds)), 3600)
    minutes, secs = divmod(rest, 60)
    days, hours = divmod(hours, 24)
    text = f"{hours}h {minutes:02d}m {secs:02d}s"
    return f"{days}d {text}" if days else text


def summarize_records(label: str, responses: list, seconds: float) -> dict:
    records = [r for r in responses if isinstance(r, dict)]
    failed = len(responses) - len(records)
    truncated = sum(r.get("finish_reason") == "length" for r in records)
    prompt = [r["prompt_tokens"] or 0 for r in records]
    completion = [r["completion_tokens"] or 0 for r in records]
    print(f"{label}: {len(responses)} requests in {seconds:.1f} s "
          f"({len(responses) / seconds:.2f} calls/s), {failed} failed, "
          f"{truncated} cut off at max_tokens")
    if records:
        print(f"    mean prompt tokens {sum(prompt) / len(prompt):.0f}, "
              f"mean completion tokens {sum(completion) / len(completion):.0f}")
    return {"seconds": seconds, "failed": failed}


async def time_one_generation(m, sample: int, concurrency: int | None,
                              train_records, Y_train, test_records, Y_test, majority):
    client = m.MeteredLLMClient() if concurrency is None else m.MeteredLLMClient(max_concurrency=concurrency)
    with open(m.INITIALIZATION_SYSTEM_PROMPT_FILE, "r") as f:
        init_system_prompt = f.read()
    with open(m.INITIALIZATION_USER_PROMPT_FILE, "r") as f:
        init_user_prompt = f.read()
    message = client.build_message(init_system_prompt, init_user_prompt)

    print(f"Model: {await client.model_name()}")

    # Initialization batch (generation 1's LLM work)
    start = time.perf_counter()
    responses = await client.chat_many([message] * sample)
    init = summarize_records("Initialization batch", responses, time.perf_counter() - start)
    population = [m.initialize_individual(genome, 0) for genome in m.response_genomes(responses)]

    # Evaluation on training cases, and the per-generation record on test cases
    start = time.perf_counter()
    m.evaluate_population(population, train_records, Y_train)
    evaluation_seconds = time.perf_counter() - start
    best = min(population, key=lambda i: i["total_error"])
    start = time.perf_counter()
    m.generation_record(1, population, best, Y_train, test_records, Y_test, majority)
    record_seconds = time.perf_counter() - start
    print(f"Evaluation of {sample} programs: training {evaluation_seconds:.2f} s, "
          f"test record {record_seconds:.2f} s")

    # Mutation batch (every later generation's LLM work), through the script's own
    #   lexicase selection and mutate_group
    error_groups, group_members = m.group_by_error_vector(population)
    parents = [m.lexicase_select(error_groups, group_members) for _ in range(sample)]
    calls_before, seconds_before = client.calls, client.seconds
    start = time.perf_counter()
    try:
        children = await m.mutate_group(parents, client)
    except TypeError:
        # mutate_group reads response["text"], which fails if a request came back as an
        #   exception (failed request)
        sys.exit("A mutation request failed, and mutate_group cannot handle failed "
                 "requests. Fix that, or check the server, and try again")
    mutation_seconds = time.perf_counter() - start
    valid = sum(child["genome"] is not None and child["genome"] != "" for child in children)
    print(f"Mutation batch: {client.calls - calls_before} requests in {mutation_seconds:.1f} s "
          f"({(client.calls - calls_before) / mutation_seconds:.2f} calls/s), "
          f"{valid} of {sample} with a code block")

    return init["seconds"], mutation_seconds, evaluation_seconds + record_seconds, client


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_file")
    parser.add_argument("--script", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                         "llm_gp_curves.py"))
    parser.add_argument("--sample", type=int, default=None,
                        help="requests per timed batch (default: POPULATION_SIZE)")
    parser.add_argument("--concurrency", type=int, default=None,
                        help="max_concurrency, if llm_gp_curves.py does not use LLMClient's default")
    args = parser.parse_args()

    m = load_curves_script(args.script, args.data_file)
    random.seed(0)
    sample = args.sample or m.POPULATION_SIZE
    scale = m.POPULATION_SIZE / sample

    # Fold 0 of the same folds as every other script
    data = pd.read_csv(args.data_file)
    X = data.drop("labels", axis=1)
    Y = data["labels"]
    classes = sorted(Y.unique())
    Y_int = (Y == classes[1]).to_numpy().astype(int)
    folds = list(StratifiedKFold(n_splits=m.N_SPLITS, shuffle=True, random_state=42).split(X, Y))
    train_index, test_index = folds[0]
    train_records = X.iloc[train_index].to_dict("records")
    test_records = X.iloc[test_index].to_dict("records")
    Y_train, Y_test = Y_int[train_index], Y_int[test_index]
    majority = int(Y_train.mean() > 0.5)

    print(f"Settings from {args.script}: population {m.POPULATION_SIZE}, generations "
          f"{m.MAX_GENERATIONS}, runs {m.N_RUNS}, folds {m.N_SPLITS}, N_JOBS {m.N_JOBS}; "
          f"timing {sample} requests per batch")
    init_seconds, mutation_seconds, evaluation_seconds, client = asyncio.run(time_one_generation(
        m, sample, args.concurrency, train_records, Y_train, test_records, Y_test, majority))

    # Scale the sample up to a full generation, then to every fit
    generation_one = (init_seconds + evaluation_seconds) * scale
    later_generation = (mutation_seconds + evaluation_seconds) * scale
    per_fit = generation_one + (m.MAX_GENERATIONS - 1) * later_generation
    fits = m.N_RUNS * m.N_SPLITS
    total = math.ceil(fits / m.N_JOBS) * per_fit
    calls = fits * m.POPULATION_SIZE * m.MAX_GENERATIONS

    print()
    print(f"Estimated time per generation: {format_duration(later_generation)}")
    print(f"Estimated time per fit ({m.MAX_GENERATIONS} generations): {format_duration(per_fit)}")
    print(f"Estimated total ({fits} fits, {calls:,} LLM calls): {format_duration(total)}")
    if m.N_JOBS != 1:
        print("Warning: N_JOBS is not 1, and fits share the LLM server, so the total "
              "above is only a rough guess")
    if client.failed_calls:
        print(f"Warning: {client.failed_calls} requests failed while timing")


if __name__ == "__main__":
    main()
