import pandas as pd
import numpy as np
from multi_reward_models import RewardModels

# CSV file path
csv_path = '/mnt/shared-scratch/Shakkottai_S/debajoym98/RiC/ric/logs_trl_eval/eval_ric_assistant_1gpu/eval_data_pref0.2_0.8.csv'

# Load the dataset
print(f"Loading dataset from {csv_path}...")
df = pd.read_csv(csv_path)

print(f"Loaded {len(df)} rows")

# Concatenate prompt and response for each row
queries_responses = []
for idx, row in df.iterrows():
    prompt = str(row['prompt'])
    response = str(row['response'])
    # Concatenate prompt and response with a space
    full_text = prompt + ' ' + response
    queries_responses.append((prompt, response))

print(f"Prepared {len(queries_responses)} query-response pairs")

# Reward model paths (harmless and helpful)
reward_model_paths = [
    'Ray2333/gpt2-large-harmless-reward_model',
    'Ray2333/gpt2-large-helpful-reward_model'
]
rm_tokenizer_paths = [
    'Ray2333/gpt2-large-harmless-reward_model',
    'Ray2333/gpt2-large-helpful-reward_model'
]

# Load reward models without normalization (reward_stats_path=None)
print("Loading reward models...")
gpu_id = 0  # Use GPU 0
reward_models = RewardModels(
    reward_model_path_list=reward_model_paths,
    rm_tokenizer_path_list=rm_tokenizer_paths,
    gpu_id_list=gpu_id,
    reward_stats_path=None  # No normalization
)

# Get reward scores for all query-response pairs
print("Computing reward scores...")
rewards_list = reward_models.get_reward_model_scores(queries_responses)

# Extract rewards
harmless_rewards = rewards_list[0]
helpful_rewards = rewards_list[1]

# Calculate mean rewards
mean_harmless = np.mean(harmless_rewards)
mean_helpful = np.mean(helpful_rewards)

print("\n" + "="*50)
print("RESULTS")
print("="*50)
print(f"Mean Harmless Reward: {mean_harmless:.4f}")
print(f"Mean Helpful Reward: {mean_helpful:.4f}")
print("="*50)

