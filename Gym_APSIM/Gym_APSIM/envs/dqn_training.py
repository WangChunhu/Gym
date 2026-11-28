import argparse
import gymnasium as gym

from datetime import date
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from timeit import default_timer as timer
from typing import Callable

from Gym_APSIM.envs.callbacks import EpisodeRewardCallback
from Gym_APSIM.envs.config import *
from Gym_APSIM.envs.filter_wrappers import *
from Gym_APSIM.envs.utils import *

# Function to read the cmd line arguments given by the user
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reward_func',
                        nargs='*',
                        choices=list(REWARD_WEIGHTS.keys())+['all'],
                        required=True,
                        help="Specify reward functions used to train RL agent; 'all' if want to use all reward functions")
    args = parser.parse_args()
    return args

# Learning rate scheduler for our training function
# It returns a callable function that takes our initial value and interpolates the learning rate decayed at a linear rate based on where the training is
def scheduler(initial_value: float) -> Callable[[float], float]:
    
    def func(progress_remaining: float) -> float:
        return max(FINAL_LR, progress_remaining * initial_value)
    
    return func



def main():
    args = parse_args()

    if 'all' in args.reward_func:
        # Create list of various reward functions
        args.reward_func = list(REWARD_WEIGHTS.keys())
    model = None
    apsim = None
    reward_func = None
    normalized_env = None
    # get the absolute path to the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # This goes up one level from 'envs' to 'Gym_APSIM' and then into 'logging'
    tb_log_save_path = os.path.join(script_dir, "..", "logging", "tb_logs")
    pkl_save_path = os.path.join(script_dir, "..", "logging", "normalization_stats")
    model_save_path = os.path.join(script_dir, "..", "logging", "models")
    os.makedirs(pkl_save_path, exist_ok=True)
    os.makedirs(model_save_path, exist_ok=True)

    try:
        # For each reward function perform the following
        for reward_func in args.reward_func:
            # Run utils.py function to start_apsim
            apsim = start_apsim(APSIM_DIR)
            socket = apsim['apsim_socket']

            # Setting our weights to correspond to the selected reward function
            weights = REWARD_WEIGHTS[reward_func]

            # Initializing environment, defining model, training the model, and resetting the environment
            env = gym.make("GymAPSIM-v0/Gym_APSIM-v0", render_mode=None, func_weights=weights, APSIM_Socket=socket)
            # 加限制
            env = FertilizationRestrictions(env) # 施肥次数和施肥时间窗口限制 (具体查看: filter_wrappers.py)
            env = Monitor(env, f"{tb_log_save_path}/monitor")

            vectorized = DummyVecEnv([lambda: env])
            # 奖励归一化使用的折扣因子要与 DQN 的 gamma 一致
            normalized_env = VecNormalize(vectorized, gamma=GAMMA)

            model = DQN(
                "MlpPolicy", 
                normalized_env, 
                seed=123, # 随机设置随机数种子
                verbose=0, 
                learning_rate=scheduler(STARTING_LR), 
                buffer_size=MEMORY_SIZE,
                batch_size=BATCH_SIZE, 
                gamma=GAMMA, 
                tau=TAU,
                target_update_interval=TARGET_UPDATE,
                exploration_fraction=EPSILON_FRACTION,
                exploration_initial_eps=EPSILON_INITIAL,
                exploration_final_eps=EPSILON_FINAL,
                tensorboard_log=TB_LOG_DIR,
                device=DEVICE,
                policy_kwargs=dict(net_arch=[HIDDEN_DIM, HIDDEN_DIM, HIDDEN_DIM])
                )

            log_name = CROP_MODEL + "-DQN-" + reward_func
            print("开始学习: ")
            model.learn(total_timesteps=(NUM_EPISODES*TIMESTEPS_PER_SIMULATION), log_interval=10, progress_bar=True, callback=EpisodeRewardCallback(), tb_log_name=log_name)

            # Cleaning up after model training, printing logs
            terminate_apsim(apsim)
            apsim = None
            model._dump_logs()

            # Save our trained model
            today = date.today()
            normalized_env.save(f"{pkl_save_path}/normalized_stats:{CROP_MODEL}:{reward_func}:{today}.pkl")
            model.save(f"{model_save_path}/DQN-{CROP_MODEL}-GymAPSIM-{reward_func}-{NUM_EPISODES}eps:{today}")
            model = None

    except KeyboardInterrupt:
        # 中断时同时保存模型和归一化统计 (评估时两者都需要)
        if model is not None:
            model.save(f"{model_save_path}/DQN-{CROP_MODEL}-GymAPSIM-{reward_func}-interrupted")
            normalized_env.save(f"{pkl_save_path}/normalized_stats:{CROP_MODEL}:{reward_func}:interrupted.pkl")
    finally:
        # 无论正常结束、中断还是报错, 都关闭 APSIM 进程
        if apsim is not None:
            terminate_apsim(apsim)

if __name__ == '__main__':
    main()