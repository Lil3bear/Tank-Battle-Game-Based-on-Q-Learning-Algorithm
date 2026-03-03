"""
Pygame渲染器
"""
import pygame
import numpy as np
from typing import Dict, List


class Renderer:
    """游戏渲染器"""
    
    def __init__(self, width: int = 800, height: int = 600):
        pygame.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Tank Battle RL")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 24)
        self.small_font = pygame.font.Font(None, 18)
        
        # 颜色定义
        self.colors = {
            'background': (50, 50, 50),
            'tank_0': (0, 150, 255),      # 蓝色
            'tank_1': (255, 50, 50),      # 红色
            'tank_2': (50, 255, 50),      # 绿色
            'tank_3': (255, 255, 50),     # 黄色
            'bullet': (255, 255, 0),
            'obstacle': (100, 100, 100),
            'obstacle_destructible': (150, 100, 50),
            'powerup_shield': (100, 200, 255),
            'powerup_speed': (255, 200, 100),
            'powerup_power': (255, 100, 100),
            'hp_bar_bg': (50, 50, 50),
            'hp_bar_fg': (0, 255, 0),
            'shield': (100, 200, 255, 100)
        }
    
    def render(self, state: Dict):
        """渲染游戏状态"""
        self.screen.fill(self.colors['background'])
        
        # 渲染障碍物
        for obs in state['obstacles']:
            color = self.colors['obstacle_destructible'] if obs['destructible'] else self.colors['obstacle']
            pygame.draw.rect(self.screen, color, 
                           (obs['x'], obs['y'], obs['width'], obs['height']))
        
        # 渲染道具
        for powerup in state['powerups']:
            if powerup['type'] == 0:  # SHIELD
                color = self.colors['powerup_shield']
            elif powerup['type'] == 1:  # SPEED
                color = self.colors['powerup_speed']
            else:  # POWER
                color = self.colors['powerup_power']
            
            pygame.draw.circle(self.screen, color, 
                             (int(powerup['x'] + 10), int(powerup['y'] + 10)), 10)
            pygame.draw.circle(self.screen, (255, 255, 255), 
                             (int(powerup['x'] + 10), int(powerup['y'] + 10)), 10, 2)
        
        # 渲染子弹
        for bullet in state['bullets']:
            pygame.draw.circle(self.screen, self.colors['bullet'],
                             (int(bullet['x']), int(bullet['y'])), 3)
        
        # 渲染坦克
        for tank in state['tanks']:
            if not tank['alive']:
                continue
            
            tank_id = tank['id']
            color = self.colors.get(f'tank_{tank_id}', self.colors['tank_0'])
            
            # 绘制坦克主体
            tank_rect = pygame.Rect(tank['x'], tank['y'], 40, 40)
            pygame.draw.rect(self.screen, color, tank_rect)
            pygame.draw.rect(self.screen, (255, 255, 255), tank_rect, 2)
            
            # 绘制护盾效果
            if tank['has_shield']:
                shield_surface = pygame.Surface((50, 50), pygame.SRCALPHA)
                pygame.draw.circle(shield_surface, self.colors['shield'], (25, 25), 25)
                self.screen.blit(shield_surface, (tank['x'] - 5, tank['y'] - 5))
            
            # 绘制方向指示器
            center_x = tank['x'] + 20
            center_y = tank['y'] + 20
            direction = tank['direction']
            
            if direction == 0:  # UP
                points = [(center_x, center_y - 15), 
                         (center_x - 8, center_y - 5), 
                         (center_x + 8, center_y - 5)]
            elif direction == 1:  # DOWN
                points = [(center_x, center_y + 15), 
                         (center_x - 8, center_y + 5), 
                         (center_x + 8, center_y + 5)]
            elif direction == 2:  # LEFT
                points = [(center_x - 15, center_y), 
                         (center_x - 5, center_y - 8), 
                         (center_x - 5, center_y + 8)]
            else:  # RIGHT
                points = [(center_x + 15, center_y), 
                         (center_x + 5, center_y - 8), 
                         (center_x + 5, center_y + 8)]
            
            pygame.draw.polygon(self.screen, (255, 255, 255), points)
            
            # 绘制血条
            hp_ratio = tank['hp'] / tank['max_hp']
            hp_bar_width = 40
            hp_bar_height = 5
            hp_bar_x = tank['x']
            hp_bar_y = tank['y'] - 10
            
            pygame.draw.rect(self.screen, self.colors['hp_bar_bg'],
                           (hp_bar_x, hp_bar_y, hp_bar_width, hp_bar_height))
            pygame.draw.rect(self.screen, self.colors['hp_bar_fg'],
                           (hp_bar_x, hp_bar_y, hp_bar_width * hp_ratio, hp_bar_height))
            
            # 绘制ID
            id_text = self.small_font.render(f"T{tank_id}", True, (255, 255, 255))
            self.screen.blit(id_text, (tank['x'] + 12, tank['y'] + 12))
        
        # 渲染UI信息
        self._render_ui(state)
        
        pygame.display.flip()
        self.clock.tick(60)
    
    def _render_ui(self, state: Dict):
        """渲染UI信息"""
        # 步数信息
        step_text = self.font.render(f"Step: {state['step']}/{state['max_steps']}", 
                                     True, (255, 255, 255))
        self.screen.blit(step_text, (10, 10))
        
        # 坦克信息
        y_offset = 40
        for tank in state['tanks']:
            tank_id = tank['id']
            color = self.colors.get(f'tank_{tank_id}', self.colors['tank_0'])
            
            status = "Alive" if tank['alive'] else "Dead"
            info_text = self.font.render(
                f"Tank {tank_id}: HP={tank['hp']}/{tank['max_hp']} [{status}]",
                True, color
            )
            self.screen.blit(info_text, (10, y_offset))
            y_offset += 30
        
        # 控制说明（右下角）
        control_texts = [
            "Controls:",
            "Player 1: WASD + SPACE",
            "Player 2: Arrows + ENTER"
        ]
        y_start = self.height - 80
        for i, text in enumerate(control_texts):
            control_text = self.small_font.render(text, True, (200, 200, 200))
            self.screen.blit(control_text, (self.width - 200, y_start + i * 20))
    
    def close(self):
        """关闭渲染器"""
        pygame.quit()
    
    def handle_events(self) -> bool:
        """处理事件，返回是否继续运行"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
        return True
