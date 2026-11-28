import gymnasium as gym

from Gym_APSIM.envs.config import *

class FertilizationRestrictions(gym.ActionWrapper):
    def __init__(self, env):
        super().__init__(env)

    # Two cases to handle: Action space including irrigation and action space without
    def action(self, action):
        # If we've reached our max fertilizations value, DO NOT FERTILIZE
        if self.env.get_wrapper_attr("current_fertilizations") >= MAX_FERTILIZATIONS: # env.get_wrapper_attr: 提取gym_apsim_env.py中GymAPSIMEnv类的属性
            if INC_IRRIGATION:
                return action % N_IRRIG_LEVELS
            else:
                return 0
        # If the day of the year is more than thirty days before or after the sowing date, DO NOT FERTILIZE
        if abs(self.env.get_wrapper_attr("day_of_year") - int(SOWING_DATE.strftime("%j"))) > 30:
            if INC_IRRIGATION:
                return action % N_IRRIG_LEVELS
            else:
                return 0
        
        # If no changes were made to action, return original action
        return action