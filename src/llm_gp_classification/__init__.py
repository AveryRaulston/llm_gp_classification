import pandas as pd
from llm_client import LLMClient, extract_code
from sklearn.metrics import f1_score

import asyncio
import sys
import tomllib
import random
from string import Template
from typing import TypedDict

DATA_FILE = sys.argv[1]
RESULT_FILE = sys.argv[2]
INITIALIZATION_SYSTEM_PROMPT_FILE = sys.argv[3]
INITIALIZATION_USER_PROMPT_FILE = sys.argv[4]
MUTATION_SYSTEM_PROMPT_FILE = sys.argv[5]
MUTATION_USER_PROMPT_FILE = sys.argv[6]
POPULATION_SIZE = 10
MAX_GENERATIONS = 15
MUTATION_OPTIONS = [
    "tweak_constants",
    "modify_helper",
    "replace_helper",
    "add_helper",
    "remove_helper",
    "modify_main",
]


class Individual(TypedDict):
    genome: str
    fitness: float
    scores: dict[str, float]


Population = list[Individual]


# Purpose: initialises a single individual, defaults to a fitness of 0
def initialize_individual(
    genome: str,
    fitness: int = 0,
    scores: dict[str, float] | None = None 
) -> Individual:
    if scores is None:
        scores = {"macro_f1": 0, "class_0_f1": 0, "class_1_f1": 0}
    return {"genome": genome, "fitness": fitness, "scores": scores}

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
    genomes = [extract_code(response["text"]) for response in responses]  # type: ignore
    population = [initialize_individual(genome, 0) for genome in genomes]  # type: ignore
    return population


# Purpose: Evaluates an individual.
# Note:    Modifies individual, does not return a new one
def evaluate_individual(individual: Individual, X: pd.DataFrame, Y: pd.Series) -> None:
    if individual['genome'] == '':
        individual['fitness'] = 0
        return

    namespace = {}
    exec(
        compile(individual["genome"], "<individual>", "exec"), namespace
    )  # defines functions; calls nothing yet
    f = namespace["main"]

    predictions = [f(d) for d in X.to_dict("records")]
    fitness = f1_score(Y, predictions, average="macro")
    class_0_f1 = f1_score(Y, predictions, pos_label=0, average="binary")
    class_1_f1 = f1_score(Y, predictions, pos_label=1, average="binary")

    individual["fitness"] = fitness
    individual["scores"]["macro_f1"] = fitness
    individual["scores"]["class_0_f1"] = class_0_f1
    individual["scores"]["class_1_f1"] = class_1_f1


# Purpose: Evaluates a population.
# Note:    Modifies pop in place
def evaluate_population(pop: Population, X: pd.DataFrame, Y: pd.Series) -> None:
    for i in pop:
        try:
            evaluate_individual(i, X, Y)
        except:
            i["fitness"] = 0
            i["scores"]["macro_f1"] = 0
            i["scores"]["class_0_f1"] = 0
            i["scores"]["class_1_f1"] = 0


# Purpose: Sorts a population by fitness
# Note:    Modifies population in place
def rank_group(population: Population) -> None:
    population.sort(key=lambda ind: ind["fitness"], reverse=False)


# Purpose: Selects parents for the next generation
# PreConditions: pop must be sorted by fitness
# Note: Currently uses basic rank-based selection, which isn't optimal. TODO: change this later
#       Also currently puts parents in order for crossover. This may change in the future
def parent_selection(pop: Population) -> Population:
    number_of_parents_to_keep = int(POPULATION_SIZE * 0.8)
    index_of_worst_parent_to_keep = len(pop) - number_of_parents_to_keep 
    parents = pop[index_of_worst_parent_to_keep:]
    random.shuffle(parents)
    return parents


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

# Purpose: Chooses survivors of a generation
# PreConditions: pop is sorted by fitness, and fitness values are accurate
# Note: kills off all individuals with 0 fitness, and keeps best POPULATION_SIZE number of individuals
def survivor_selection(pop: Population) -> Population:
    survivors = list(filter(lambda x: x['fitness'] != 0, pop))
    return survivors[-POPULATION_SIZE:]

async def main():
    # read data
    data = pd.read_csv(DATA_FILE)

    # TODO: fix this!!! make a train/test k-fold whatever
    # this is for testing only
    X = data.drop(["class"], axis=1)
    Y = data["class"].map({"bad": 0, "good": 1}).astype(int)  # type: ignore

    client = LLMClient()
    with open(INITIALIZATION_SYSTEM_PROMPT_FILE, "r") as f:
        init_system_prompt = f.read()

    with open(INITIALIZATION_USER_PROMPT_FILE, "r") as f:
        init_user_prompt = f.read()

    initialization_message = client.build_message(init_system_prompt, init_user_prompt)

    population = await initialize_population(client, initialization_message)
    print('built population')
    evaluate_population(population, X, Y)  # type: ignore
    rank_group(population)

    print('here')
    for gen in range(MAX_GENERATIONS):
        parents = parent_selection(population)
        mutants = await mutate_group(parents, client)
        evaluate_population(mutants, X, Y)  # type: ignore
        population = population + mutants
        rank_group(population)
        population = survivor_selection(population)
        print('gen {} finished'.format(gen))
        print('best individual macro f1: {}'.format(population[-1]['fitness']))

    for i in range(len(population)):
        name = "results/" + str(i) + ".py"
        with open(name, "w") as f:
            f.writelines(population[i]["genome"])
            f.write('\n')
            f.write(str(population[i]["fitness"]))

    # for i in range(len(mutants)):
    #     name = "results/" + str(i) + "mutant.py"
    #     with open(name, "w") as f:
    #         f.writelines(mutants[i]["genome"])
    #         f.write('\n')
    #         f.write(str(mutants[i]["fitness"]))


if __name__ == "__main__":
    asyncio.run(main())
