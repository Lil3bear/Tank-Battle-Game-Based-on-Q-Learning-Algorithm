"""
人类玩家智能体
"""
import pygame
import numpy as np


class HumanAgent:
    """人类玩家智能体"""
    
    def __init__(self, agent_id: int, control_keys: dict = None):
        self.agent_id = agent_id
        self.is_trained = True  # 人类玩家总是"已训练"
        
        # 默认控制键
        if control_keys is None:
            if agent_id == 0:
                # 玩家1: WASD + 空格
                self.control_keys = {
                    'up': pygame.K_w,
                    'down': pygame.K_s,
                    'left': pygame.K_a,
                    'right': pygame.K_d,
                    'fire': pygame.K_SPACE
                }
            else:
                # 玩家2: 方向键 + 回车
                self.control_keys = {
                    'up': pygame.K_UP,
                    'down': pygame.K_DOWN,
                    'left': pygame.K_LEFT,
                    'right': pygame.K_RIGHT,
                    'fire': pygame.K_RETURN
                }
        else:
            self.control_keys = control_keys
    
    def act(self, features: np.ndarray = None) -> int:
        """
        根据键盘输入选择动作
        
        动作映射:
        0 = MoveUp
        1 = MoveDown
        2 = MoveLeft
        3 = MoveRight
        4 = Fire
        5 = Idle
        """
        keys = pygame.key.get_pressed()
        
        # 检查按键（优先级：开火 > 移动）
        if keys[self.control_keys['fire']]:
            return 4  # Fire
        elif keys[self.control_keys['up']]:
            return 0  # MoveUp
        elif keys[self.control_keys['down']]:
            return 1  # MoveDown
        elif keys[self.control_keys['left']]:
            return 2  # MoveLeft
        elif keys[self.control_keys['right']]:
            return 3  # MoveRight
        else:
            return 5  # Idle
    
    def get_control_info(self) -> str:
        """获取控制说明"""
        key_names = {
            pygame.K_w: 'W',
            pygame.K_s: 'S',
            pygame.K_a: 'A',
            pygame.K_d: 'D',
            pygame.K_SPACE: 'SPACE',
            pygame.K_UP: '↑',
            pygame.K_DOWN: '↓',
            pygame.K_LEFT: '←',
            pygame.K_RIGHT: '→',
            pygame.K_RETURN: 'ENTER'
        }
        
        info = f"Player {self.agent_id} Controls:\n"
        info += f"  Up: {key_names.get(self.control_keys['up'], '?')}\n"
        info += f"  Down: {key_names.get(self.control_keys['down'], '?')}\n"
        info += f"  Left: {key_names.get(self.control_keys['left'], '?')}\n"
        info += f"  Right: {key_names.get(self.control_keys['right'], '?')}\n"
        info += f"  Fire: {key_names.get(self.control_keys['fire'], '?')}"
        
        return info
