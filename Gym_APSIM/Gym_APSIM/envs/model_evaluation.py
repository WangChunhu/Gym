###FIXME Could potentially come up with a new plot to visualize the performance of the model

import argparse
import json
import os
import numpy as np
import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from Gym_APSIM.envs.utils import *
from Gym_APSIM.envs.config import *
from Gym_APSIM.envs.filter_wrappers import *

_DIR = os.path.dirname(os.path.abspath(__file__)) # /home/huhu/Gym/Gym_APSIM/Gym_APSIM/envs

# Function to read the cmd line arguments given by the user
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True, help="Absolute path to saved model for the evaluation program to load")
    parser.add_argument('--reward_func',
                        nargs='*',
                        choices=list(REWARD_WEIGHTS.keys())+['all'],
                        required=True,
                        help="Specify reward functions used to train RL agent; 'all' if want to use all reward functions")
    parser.add_argument('--env_stats_path', type=str, required=True, help="Absolute path to pkl file storing environment stats for normalization")
    args = parser.parse_args()
    return args

def log_state(state):
    # state: 未归一化的一维观测向量。sw/NO3/ocarbon 各占 7 个位置, 用独立的 offset 计数
    state_dictionary = {}
    offset = 0
    for key in STATE_SPACE:
        if key == 'sw' or key == 'NO3' or key == 'ocarbon':
            state_dictionary[LOG_QUERIES[key]] = [state[offset + k] for k in range(7)]
            offset += 7
        else:
            state_dictionary[LOG_QUERIES[key]] = state[offset]
            offset += 1
    
    return state_dictionary

def log_action(day, fert, irrig):
    # 记录实际执行的动作 (经过 FertilizationRestrictions 之后), 而不是模型输出的原始动作
    action_dictionary = {}
    action_dictionary["Day"] = day
    action_dictionary["fertilizer_input"] = fert
    if INC_IRRIGATION == True:
        action_dictionary["water_irrigation"] = irrig

    return action_dictionary

def convert_np_types(object):
    if isinstance(object, list):
        return [convert_np_types(entry) for entry in object]
    elif isinstance(object, dict):
        return {k: convert_np_types(v) for k, v in object.items()}
    elif isinstance(object, np.float32):
        return float(object)
    return object

def save_state_log(state_log):
    converted_state_log = convert_np_types(state_log)
    with open("../logging/eval_logs/statedata.json", "w") as out:
        json.dump(converted_state_log, out, indent=4)

def save_action_log(action_log):
    converted_action_log = convert_np_types(action_log)
    with open("../logging/eval_logs/actiondata.json", "w") as out:
        json.dump(converted_action_log, out, indent=4)
        
def main():
    args = parse_args()

    state_log = []
    action_log = []

    # Creating necessary variables and initializing weights
    experiments = {}
    # Assumed that we will only test one reward function at a time
    reward_func = args.reward_func[0]
    pkl_path = args.env_stats_path

    weights = REWARD_WEIGHTS[reward_func]
    all_rewards = []

    # Launching APSIM using the utils.py functions
    apsim = start_apsim(APSIM_DIR)
    socket = apsim['apsim_socket']

    # Creating our environment and prepping it for normalization, loading the normalization statistics
    env = gym.make("GymAPSIM-v0/Gym_APSIM-v0", render_mode=None, func_weights = weights, APSIM_Socket=socket)
    # 加限制
    env = FertilizationRestrictions(env) # 所以目前一季内的施氮量和施氮时间是不限制的 (具体查看: filter_wrappers.py)
    vectorized = DummyVecEnv([lambda: env])
    normalized_env = VecNormalize.load(pkl_path, vectorized)

    # Making sure reward is not normalized and statistics for normalization aren't updated during evaluation
    normalized_env.training = False
    normalized_env.norm_reward = False

    # Initializing our model to the given saved model
    model = DQN.load(args.model_path, env=normalized_env)

    total_reward = 0

    # 直接与未向量化的 env 交互: VecEnv 在回合结束时会自动 reset() 并阻塞等待下一个 connect。
    # 观测用训练时保存的统计量手动归一化。
    state, info = env.reset()

    terminated = truncated = False
    # APSIM Simulation Loop
    while not(terminated or truncated):

        # Getting the next action prediction from the model given current state
        action, _states = model.predict(normalized_env.normalize_obs(state), deterministic=True)

        # Retreving next state, reward, and model info from environment step
        next_state, reward, terminated, truncated, info = env.step(int(action))

        # 记录"做动作时"的状态和实际执行的动作, 两者在同一天
        state_log.append(log_state(state))
        action_log.append(log_action(state[0], info["fert_applied"], info["irrig_applied"]))

        # Updating our state and total reward
        state = next_state
        total_reward += reward

    print("Evaluation finished")

    # Saving the rewards from the simulation
    all_rewards.append(total_reward)
    experiments[reward_func] = all_rewards

    save_state_log(state_log)
    save_action_log(action_log)

    print(experiments)
    print("Cumulative Yield: ", info["cumulative_yield"])
    print("N Input: ", info["nitrogen_input"])
    print("Irrigation: ", info["irrigation"])
    print("N Leaching: ", info["nitrogen_leaching"])

    # Closing our socket with APSIM
    terminate_apsim(apsim)



if __name__ == '__main__':
    main()