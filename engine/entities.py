"""
游戏实体类定义
"""
import numpy as np
from typing import Tuple, Optional
from enum import Enum


class Direction(Enum):
    """方向枚举"""
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3


class PowerUpType(Enum):
    """道具类型"""
    SHIELD = 0      # 护盾
    SPEED = 1       # 加速
    POWER = 2       # 强弹


class Entity:
    """游戏实体基类"""
    def __init__(self, x: float, y: float, width: float, height: float):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.alive = True
    
    def get_rect(self) -> Tuple[float, float, float, float]:
        """获取矩形边界"""
        return (self.x, self.y, self.width, self.height)
    
    def collides_with(self, other: 'Entity') -> bool:
        """检测碰撞"""
        return (self.x < other.x + other.width and
                self.x + self.width > other.x and
                self.y < other.y + other.height and
                self.y + self.height > other.y)


class Tank(Entity):
    """坦克类"""
    def __init__(self, x: float, y: float, tank_id: int, team: int = 0):
        super().__init__(x, y, width=40, height=40)
        self.tank_id = tank_id
        self.team = team
        self.direction = Direction.UP
        self.hp = 100
        self.max_hp = 100
        self.speed = 3.0
        self.base_speed = 3.0
        self.fire_cooldown = 0
        self.fire_rate = 30  # 帧数
        
        # 道具效果
        self.has_shield = False
        self.shield_duration = 0
        self.speed_boost = False
        self.speed_boost_duration = 0
        self.power_boost = False
        self.power_boost_duration = 0
        
        # 统计数据
        self.kills = 0
        self.hits = 0
        self.shots_fired = 0
        self.damage_dealt = 0
        self.damage_taken = 0
    
    def update(self):
        """更新坦克状态"""
        if self.fire_cooldown > 0:
            self.fire_cooldown -= 1
        
        # 更新道具效果
        if self.shield_duration > 0:
            self.shield_duration -= 1
            if self.shield_duration == 0:
                self.has_shield = False
        
        if self.speed_boost_duration > 0:
            self.speed_boost_duration -= 1
            if self.speed_boost_duration == 0:
                self.speed_boost = False
                self.speed = self.base_speed
        
        if self.power_boost_duration > 0:
            self.power_boost_duration -= 1
            if self.power_boost_duration == 0:
                self.power_boost = False
    
    def move(self, direction: Direction, map_width: int, map_height: int):
        """移动坦克"""
        old_x, old_y = self.x, self.y
        self.direction = direction
        
        if direction == Direction.UP:
            self.y -= self.speed
        elif direction == Direction.DOWN:
            self.y += self.speed
        elif direction == Direction.LEFT:
            self.x -= self.speed
        elif direction == Direction.RIGHT:
            self.x += self.speed
        
        # 边界检测
        self.x = max(0, min(self.x, map_width - self.width))
        self.y = max(0, min(self.y, map_height - self.height))
    
    def can_fire(self) -> bool:
        """检查是否可以开火"""
        return self.fire_cooldown == 0
    
    def fire(self) -> Optional['Bullet']:
        """开火"""
        if not self.can_fire():
            return None
        
        self.fire_cooldown = self.fire_rate
        self.shots_fired += 1
        
        # 根据方向创建子弹
        bullet_speed = 8.0
        damage = 20 if not self.power_boost else 30
        
        if self.direction == Direction.UP:
            bx, by = self.x + self.width / 2 - 2, self.y - 10
            vx, vy = 0, -bullet_speed
        elif self.direction == Direction.DOWN:
            bx, by = self.x + self.width / 2 - 2, self.y + self.height
            vx, vy = 0, bullet_speed
        elif self.direction == Direction.LEFT:
            bx, by = self.x - 10, self.y + self.height / 2 - 2
            vx, vy = -bullet_speed, 0
        else:  # RIGHT
            bx, by = self.x + self.width, self.y + self.height / 2 - 2
            vx, vy = bullet_speed, 0
        
        return Bullet(bx, by, vx, vy, self.tank_id, damage)
    
    def take_damage(self, damage: int) -> bool:
        """受到伤害，返回是否死亡"""
        if self.has_shield:
            return False
        
        self.hp -= damage
        self.damage_taken += damage
        
        if self.hp <= 0:
            self.hp = 0
            self.alive = False
            return True
        return False
    
    def apply_powerup(self, powerup_type: PowerUpType):
        """应用道具效果"""
        if powerup_type == PowerUpType.SHIELD:
            self.has_shield = True
            self.shield_duration = 300  # 5秒
        elif powerup_type == PowerUpType.SPEED:
            self.speed_boost = True
            self.speed = self.base_speed * 1.5
            self.speed_boost_duration = 300
        elif powerup_type == PowerUpType.POWER:
            self.power_boost = True
            self.power_boost_duration = 300


class Bullet(Entity):
    """子弹类"""
    def __init__(self, x: float, y: float, vx: float, vy: float, owner_id: int, damage: int = 20):
        super().__init__(x, y, width=4, height=4)
        self.vx = vx
        self.vy = vy
        self.owner_id = owner_id
        self.damage = damage
    
    def update(self, map_width: int, map_height: int):
        """更新子弹位置"""
        self.x += self.vx
        self.y += self.vy
        
        # 出界检测
        if (self.x < 0 or self.x > map_width or 
            self.y < 0 or self.y > map_height):
            self.alive = False


class PowerUp(Entity):
    """道具类"""
    def __init__(self, x: float, y: float, powerup_type: PowerUpType):
        super().__init__(x, y, width=20, height=20)
        self.powerup_type = powerup_type
        self.lifetime = 600  # 10秒后消失
    
    def update(self):
        """更新道具状态"""
        self.lifetime -= 1
        if self.lifetime <= 0:
            self.alive = False


class Obstacle(Entity):
    """障碍物类"""
    def __init__(self, x: float, y: float, width: float, height: float, destructible: bool = False):
        super().__init__(x, y, width, height)
        self.destructible = destructible
        self.hp = 50 if destructible else -1
    
    def take_damage(self, damage: int) -> bool:
        """受到伤害，返回是否被摧毁"""
        if not self.destructible:
            return False
        
        self.hp -= damage
        if self.hp <= 0:
            self.alive = False
            return True
        return False
