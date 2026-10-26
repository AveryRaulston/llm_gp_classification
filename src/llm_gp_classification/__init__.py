import pandas as pd
from llm_client import LLMClient
from scipy.io import arff
import asyncio
import sys

DATA_FILE = sys.argv[1]
RESULT_FILE = sys.argv[2]
INITIALIZATION_SYSTEM_PROMPT_FILE = sys.argv[3]
INITIALIZATION_USER_PROMPT_FILE = sys.argv[4]
POPULATION_SIZE = 10

def main():
    raw_data = arff.loadarff(DATA_FILE)
    data = pd.DataFrame(raw_data[0])

    with open(INITIALIZATION_SYSTEM_PROMPT_FILE, 'r') as f:
        init_system_prompt = f.read()

    with open(INITIALIZATION_USER_PROMPT_FILE, 'r') as f:
        init_user_prompt = f.read()
    
    client = LLMClient()
    initialization_message = client.build_message(init_system_prompt, init_user_prompt)
    init_messages = [initialization_message] * POPULATION_SIZE
    responses = asyncio.run(client.chat_many(init_messages))
    population = [response['text'] for response in responses]
    for i in range(0, 10):
        res_file = 'results/' + str(i) + '.py'
        with open(res_file, 'w') as f:
            f.writelines(population[i])
    x = 1

if __name__ == '__main__':
    main()
