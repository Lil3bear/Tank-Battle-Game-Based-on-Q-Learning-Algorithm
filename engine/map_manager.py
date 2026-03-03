"""
地图管理器
"""
import numpy as np
from typing import List, Tuple
from .entities import Obstacle, PowerUp, PowerUpType
import random


class MapType:
    """地图类型"""
    OPEN = "open"
    MAZE = "maze"
    OBSTACLES = "obstacles"


class MapManager:
    """地图管理器"""
    def __init__(self, width: int = 800, height: int = 600):
        self.width = width
        self.height = height
        self.obstacles: List[Obstacle] = []
        self.spawn_points: List[Tuple[int, int]] = []
    
    def generate_map(self, map_type: str = MapType.OPEN):
        """生成地图"""
        self.obstacles.clear()
        self.spawn_points.clear()
        
        if map_type == MapType.OPEN:
            self._generate_open_map()
        elif map_type == MapType.MAZE:
            self._generate_maze_map()
        elif map_type == MapType.OBSTACLES:
            self._generate_obstacles_map()
        
        return self.obstacles, self.spawn_points
    
    def _generate_open_map(self):
        """生成开放地图"""
        # 边界墙
        self.obstacles.append(Obstacle(0, 0, self.width, 20, False))  # 上
        self.obstacles.append(Obstacle(0, self.height - 20, self.width, 20, False))  # 下
        self.obstacles.append(Obstacle(0, 0, 20, self.height, False))  # 左
        self.obstacles.append(Obstacle(self.width - 20, 0, 20, self.height, False))  # 右
        
        # 中央掩体
        center_x, center_y = self.width // 2, self.height // 2
        self.obstacles.append(Obstacle(center_x - 60, center_y - 60, 40, 40, True))
        self.obstacles.append(Obstacle(center_x + 20, center_y - 60, 40, 40, True))
        self.obstacles.append(Obstacle(center_x - 60, center_y + 20, 40, 40, True))
        self.obstacles.append(Obstacle(center_x + 20, center_y + 20, 40, 40, True))
        
        # 生成点（四角）
        margin = 80
        self.spawn_points = [
            (margin, margin),
            (self.width - margin, margin),
            (margin, self.height - margin),
            (self.width - margin, self.height - margin)
        ]
    
    def _generate_maze_map(self):
        """生成迷宫地图"""
        # 边界墙
        self.obstacles.append(Obstacle(0, 0, self.width, 20, False))
        self.obstacles.append(Obstacle(0, self.height - 20, self.width, 20, False))
        self.obstacles.append(Obstacle(0, 0, 20, self.height, False))
        self.obstacles.append(Obstacle(self.width - 20, 0, 20, self.height, False))
        
        # 简单迷宫结构
        wall_thickness = 20
        wall_length = 150
        
        # 横向墙
        for i in range(3):
            y = 100 + i * 200
            for j in range(3):
                x = 100 + j * 250
                if random.random() > 0.3:  # 70%概率生成墙
                    self.obstacles.append(Obstacle(x, y, wall_length, wall_thickness, True))
        
        # 纵向墙
        for i in range(3):
            x = 100 + i * 250
            for j in range(2):
                y = 150 + j * 200
                if random.random() > 0.3:
                    self.obstacles.append(Obstacle(x, y, wall_thickness, wall_length, True))
        
        # 生成点
        self.spawn_points = [
            (50, 50),
            (self.width - 50, 50),
            (50, self.height - 50),
            (self.width - 50, self.height - 50)
        ]
    
    def _generate_obstacles_map(self):
        """生成障碍物地图"""
        # 边界墙
        self.obstacles.append(Obstacle(0, 0, self.width, 20, False))
        self.obstacles.append(Obstacle(0, self.height - 20, self.width, 20, False))
        self.obstacles.append(Obstacle(0, 0, 20, self.height, False))
        self.obstacles.append(Obstacle(self.width - 20, 0, 20, self.height, False))
        
        # 随机障碍物
        num_obstacles = 20
        for _ in range(num_obstacles):
            x = random.randint(100, self.width - 150)
            y = random.randint(100, self.height - 150)
            w = random.randint(40, 80)
            h = random.randint(40, 80)
            destructible = random.random() > 0.5
            self.obstacles.append(Obstacle(x, y, w, h, destructible))
        
        # 生成点
        self.spawn_points = [
            (50, 50),
            (self.width - 50, 50),
            (50, self.height - 50),
            (self.width - 50, self.height - 50)
        ]
    
    def get_random_spawn_point(self) -> Tuple[int, int]:
        """获取随机生成点"""
        return random.choice(self.spawn_points)
    
    def get_random_powerup_location(self) -> Tuple[int, int]:
        """获取随机道具生成位置"""
        while True:
            x = random.randint(50, self.width - 50)
            y = random.randint(50, self.height - 50)
            
            # 检查是否与障碍物重叠
            temp_entity = Obstacle(x, y, 20, 20, False)
            collision = False
            for obs in self.obstacles:
                if obs.alive and temp_entity.collides_with(obs):
                    collision = True
                    break
            
            if not collision:
                return (x, y)
