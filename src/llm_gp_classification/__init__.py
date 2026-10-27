import pandas as pd
from llm_client import LLMClient, extract_code
from sklearn.metrics import f1_score

import asyncio
import sys
import random
from typing import TypedDict

DATA_FILE = sys.argv[1]
RESULT_FILE = sys.argv[2]
INITIALIZATION_SYSTEM_PROMPT_FILE = sys.argv[3]
INITIALIZATION_USER_PROMPT_FILE = sys.argv[4]
POPULATION_SIZE = 100

class Individual(TypedDict):
    genome: str
    fitness: float

Population = list[Individual]

# Purpose: initialises a single individual, defaults to a fitness of 0
def initialize_individual(genome: str, fitness: int = 0) -> Individual:
    return {"genome": genome, "fitness": fitness}

def initialize_population(client: LLMClient, system_prompt: str, user_prompt: str) -> Population:
    initialization_message = client.build_message(system_prompt, user_prompt)
    init_messages = [initialization_message] * POPULATION_SIZE

    # init population
    responses = asyncio.run(client.chat_many(init_messages))
    genomes = [extract_code(response['text']) for response in responses] #type: ignore
    population = [initialize_individual(genome, 0) for genome in genomes] #type: ignore
    return population

# Purpose: Evaluates an individual.
# Note:    Modifies individual, does not return a new one
def evaluate_individual(individual: Individual, X: pd.DataFrame, Y: pd.Series) -> None:
    namespace = {}
    exec(compile(individual['genome'], '<individual>', 'exec'), namespace)  # defines functions; calls nothing yet
    f = namespace['main']
    predictions = [f(d) for d in X.to_dict('records')]
    fitness = f1_score(Y, predictions, average='macro')
    individual['fitness'] = fitness

# Purpose: Evaluates a population.
# Note:    Modifies pop in place
def evaluate_population(pop: Population, X: pd.DataFrame, Y: pd.Series) -> None:
    for i in pop:
        try:
            evaluate_individual(i, X, Y)
        except:
            i['fitness'] = 0

# Purpose: Sorts a population by fitness
# Note:    Modifies population in place
def rank_group(population: Population) -> None:
    population.sort(key=lambda ind: ind["fitness"], reverse=False)

# Purpose: Selects parents for the next generation
# PreConditions: pop must be sorted by fitness
# Note: Currently uses basic rank-based selection, which isn't optimal. TODO: change this later
#       Also currently puts parents in order for crossover. This may change in the future
def parent_selection(pop: Population) -> Population:
    parents = pop[len(pop) - int(POPULATION_SIZE * 0.8) : ]
    random.shuffle(parents)
    return parents

def main():
    # read data
    data = pd.read_csv(DATA_FILE)

    # TODO: fix this!!! make a train/test k-fold whatever
    # this is for testing only
    X = data.drop(['class'], axis=1)
    Y = data['class'].map({'bad': 0, 'good': 1}).astype(int) #type: ignore

    client = LLMClient()
    with open(INITIALIZATION_SYSTEM_PROMPT_FILE, 'r') as f:
        init_system_prompt = f.read()

    with open(INITIALIZATION_USER_PROMPT_FILE, 'r') as f:
        init_user_prompt = f.read()
    
    population = initialize_population(client, init_system_prompt, init_user_prompt)
    evaluate_population(population, X, Y)  #type: ignore
    rank_group(population)
    parents = parent_selection(population)

    for i in range(len(population)):
        name = 'results/' + str(i) + '.py'
        with open(name, 'w') as f:
            f.writelines(population[i]['genome'])
        print(population[i]['fitness'])


    # rank population
    


if __name__ == '__main__':
    main()
