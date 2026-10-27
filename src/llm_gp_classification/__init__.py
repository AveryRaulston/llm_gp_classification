import pandas as pd
from llm_client import LLMClient, extract_code
from sklearn.metrics import f1_score

import asyncio
import sys
from typing import TypedDict

DATA_FILE = sys.argv[1]
RESULT_FILE = sys.argv[2]
INITIALIZATION_SYSTEM_PROMPT_FILE = sys.argv[3]
INITIALIZATION_USER_PROMPT_FILE = sys.argv[4]
POPULATION_SIZE = 10

class Individual(TypedDict):
    genome: str
    fitness: float

Population = list[Individual]

def initialize_individual(genome: str, fitness: int) -> Individual:
    return {"genome": genome, "fitness": fitness}

def initialize_population(client: LLMClient, system_prompt: str, user_prompt: str) -> Population:
    initialization_message = client.build_message(system_prompt, user_prompt)
    init_messages = [initialization_message] * POPULATION_SIZE

    # init population
    responses = asyncio.run(client.chat_many(init_messages))
    genomes = [extract_code(response['text']) for response in responses]
    population = [initialize_individual(genome, 0) for genome in genomes]
    return population

def evaluate_individual(individual: Individual, X: pd.DataFrame, Y: pd.Series) -> None:
    namespace = {}
    exec(compile(individual['genome'], '<individual>', 'exec'), namespace)  # defines functions; calls nothing yet
    f = namespace['main']
    predictions = pd.Series([f(d) for d in X.to_dict('records')], index=X.index)
    fitness = f1_score(Y, predictions)
    individual['fitness'] = fitness


def evaluate_population(pop: Population, X: pd.DataFrame, Y: pd.Series) -> None:
    for i in pop:
        evaluate_individual(i, X, Y)

def rank_group(population: Population) -> None:
    population.sort(key=lambda ind: ind["fitness"], reverse=False)

def main():
    # read data
    data = pd.read_csv(DATA_FILE)

    # TODO: fix this!!! make a train/test k-fold whatever
    # this is for testing only
    X = data.drop(['class'], axis=1)
    Y = data['class'].replace('bad', 0).replace('good', 1)

    client = LLMClient()
    with open(INITIALIZATION_SYSTEM_PROMPT_FILE, 'r') as f:
        init_system_prompt = f.read()

    with open(INITIALIZATION_USER_PROMPT_FILE, 'r') as f:
        init_user_prompt = f.read()
    
    population = initialize_population(client, init_system_prompt, init_user_prompt)
    evaluate_population(population, X, Y) #type: ignore
    rank_group(population)

    for i in range(len(population)):
        name = 'results/' + str(i) + '.py'
        with open(name, 'w') as f:
            f.writelines(population[i]['genome'])
        print(population[i]['fitness'])


    # rank population
    


if __name__ == '__main__':
    main()
