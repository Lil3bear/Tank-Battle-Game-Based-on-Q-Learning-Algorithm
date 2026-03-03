"""
状态离散化器
将连续状态空间离散化为有限状态
"""
import numpy as np
from typing import Tuple


class StateDiscretizer:
    """状态离散化器"""
    
    def __init__(self, map_width: int = 800, map_height: int = 600,
                 grid_size_x: int = 20, grid_size_y: int = 15):
        self.map_width = map_width
        self.map_height = map_height
        self.grid_size_x = grid_size_x
        self.grid_size_y = grid_size_y
        
        # 计算每个网格的大小
        self.cell_width = map_width / grid_size_x
        self.cell_height = map_height / grid_size_y
        
        # 状态空间维度
        self.n_position_states = grid_size_x * grid_size_y  # 位置
        self.n_direction_states = 4  # 方向（上下左右）
        self.n_hp_states = 5  # 血量等级
        self.n_enemy_direction_states = 9  # 敌人方向（8方向+无敌人）
        self.n_enemy_distance_states = 4  # 敌人距离（近中远+无敌人）
        
        # 总状态数
        self.total_states = (self.n_position_states * 
                            self.n_direction_states * 
                            self.n_hp_states * 
                            self.n_enemy_direction_states * 
                            self.n_enemy_distance_states)
        
        print(f"状态空间大小: {self.total_states:,}")
    
    def discretize(self, features: np.ndarray) -> int:
        """
        将连续特征离散化为状态ID
        
        特征索引:
        0-1: 自身位置 (x, y) - 归一化到 [0, 1]
        2: 自身方向 (0-3)
        3: 自身血量 (0-1)
        6-7: 最近敌人相对位置 (dx, dy) - 归一化
        """
        # 1. 位置离散化
        x_norm = features[0]  # 已归一化
        y_norm = features[1]
        
        grid_x = int(x_norm * self.grid_size_x)
        grid_y = int(y_norm * self.grid_size_y)
        
        # 边界检查
        grid_x = max(0, min(grid_x, self.grid_size_x - 1))
        grid_y = max(0, min(grid_y, self.grid_size_y - 1))
        
        position_state = grid_y * self.grid_size_x + grid_x
        
        # 2. 方向离散化
        # Robustly map normalized direction back to {0,1,2,3}
        direction = int(round(float(features[2]) * 3))
        direction_state = max(0, min(direction, 3))
        
        # 3. 血量离散化（5个等级）
        hp = features[3]
        if hp <= 0.2:
            hp_state = 0
        elif hp <= 0.4:
            hp_state = 1
        elif hp <= 0.6:
            hp_state = 2
        elif hp <= 0.8:
            hp_state = 3
        else:
            hp_state = 4
        
        # 4. 敌人相对方向（8方向+无敌人）
        enemy_dx = features[6]
        enemy_dy = features[7]
        
        if abs(enemy_dx) < 0.01 and abs(enemy_dy) < 0.01:
            # 无敌人或敌人在同一位置
            enemy_direction_state = 8
        else:
            # 计算角度
            angle = np.arctan2(enemy_dy, enemy_dx)
            # 转换为8方向（0-7）
            direction_idx = int((angle + np.pi) / (2 * np.pi) * 8) % 8
            enemy_direction_state = direction_idx
        
        # 5. 敌人距离（近中远+无敌人）
        enemy_dist = np.sqrt(enemy_dx**2 + enemy_dy**2)
        
        if enemy_dist < 0.01:
            enemy_distance_state = 3  # 无敌人
        elif enemy_dist < 0.2:
            enemy_distance_state = 0  # 近
        elif enemy_dist < 0.5:
            enemy_distance_state = 1  # 中
        else:
            enemy_distance_state = 2  # 远
        
        # 组合状态ID
        state_id = (position_state * 
                   (self.n_direction_states * self.n_hp_states * 
                    self.n_enemy_direction_states * self.n_enemy_distance_states) +
                   direction_state * 
                   (self.n_hp_states * self.n_enemy_direction_states * 
                    self.n_enemy_distance_states) +
                   hp_state * 
                   (self.n_enemy_direction_states * self.n_enemy_distance_states) +
                   enemy_direction_state * self.n_enemy_distance_states +
                   enemy_distance_state)
        
        return int(state_id)
    
    def get_state_info(self, state_id: int) -> dict:
        """获取状态信息（用于调试）"""
        # 反向解析状态ID
        remaining = state_id
        
        enemy_distance_state = remaining % self.n_enemy_distance_states
        remaining //= self.n_enemy_distance_states
        
        enemy_direction_state = remaining % self.n_enemy_direction_states
        remaining //= self.n_enemy_direction_states
        
        hp_state = remaining % self.n_hp_states
        remaining //= self.n_hp_states
        
        direction_state = remaining % self.n_direction_states
        remaining //= self.n_direction_states
        
        position_state = remaining
        
        grid_y = position_state // self.grid_size_x
        grid_x = position_state % self.grid_size_x
        
        return {
            'grid_x': grid_x,
            'grid_y': grid_y,
            'direction': direction_state,
            'hp_level': hp_state,
            'enemy_direction': enemy_direction_state,
            'enemy_distance': enemy_distance_state
        }
