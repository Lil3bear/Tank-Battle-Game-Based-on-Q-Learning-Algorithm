"""
Core game engine.
"""
import random
from typing import Dict, List, Tuple

import numpy as np

from .entities import Bullet, Direction, Obstacle, PowerUp, PowerUpType, Tank
from .map_manager import MapManager, MapType


class GameEngine:
    """Tank battle simulation environment."""

    def __init__(
        self,
        width: int = 800,
        height: int = 600,
        num_tanks: int = 2,
        map_type: str = MapType.OPEN,
        max_steps: int = 5400,
    ):
        self.width = width
        self.height = height
        self.num_tanks = num_tanks
        self.map_type = map_type
        self.max_steps = max_steps

        self.tanks: List[Tank] = []
        self.bullets: List[Bullet] = []
        self.powerups: List[PowerUp] = []
        self.obstacles: List[Obstacle] = []

        self.map_manager = MapManager(width, height)

        self.step_count = 0
        self.game_over = False
        self.winner = None
        self.events: List[Dict] = []

        self.powerup_spawn_interval = 300
        self.powerup_spawn_timer = 0

        self.prev_tank_positions = {}
        self.prev_enemy_distances = {}
        self.idle_counters = {}
        self.fire_counters = {}
        self.blocked_move_counters = {}

        self.reset()

    def reset(self) -> Dict:
        self.step_count = 0
        self.game_over = False
        self.winner = None
        self.events.clear()

        self.tanks.clear()
        self.bullets.clear()
        self.powerups.clear()

        self.prev_tank_positions.clear()
        self.prev_enemy_distances.clear()
        self.idle_counters.clear()
        self.fire_counters.clear()
        self.blocked_move_counters.clear()

        self.obstacles, spawn_points = self.map_manager.generate_map(self.map_type)
        spawn_points = list(spawn_points)
        random.shuffle(spawn_points)

        for i in range(self.num_tanks):
            if i < len(spawn_points):
                x, y = spawn_points[i]
            else:
                x, y = self.map_manager.get_random_spawn_point()

            tank = Tank(x, y, tank_id=i, team=(i % 2))
            self.tanks.append(tank)

            self.prev_tank_positions[i] = (tank.x, tank.y)
            self.idle_counters[i] = 0
            self.fire_counters[i] = 0
            self.blocked_move_counters[i] = 0

        self.powerup_spawn_timer = self.powerup_spawn_interval
        return self.get_state()

    def step(self, actions: Dict[int, int]) -> Tuple[Dict, Dict[int, float], bool, Dict]:
        if self.game_over:
            return self.get_state(), {}, True, {}

        self.step_count += 1
        self.events.clear()

        for tank_id, action in actions.items():
            if tank_id >= len(self.tanks):
                continue
            tank = self.tanks[tank_id]
            if tank.alive:
                self._execute_action(tank, action)

        self._update_tanks()
        self._update_bullets()
        self._update_powerups()
        self._check_collisions()
        self._spawn_powerups()

        rewards = self._calculate_rewards()
        done = self._check_game_over()
        info = {"events": self.events.copy(), "step": self.step_count, "winner": self.winner}
        return self.get_state(), rewards, done, info

    def _execute_action(self, tank: Tank, action: int):
        moved = False

        if action == 0:
            old_x, old_y = tank.x, tank.y
            tank.move(Direction.UP, self.width, self.height)
            if self._check_tank_obstacle_collision(tank):
                tank.x, tank.y = old_x, old_y
            else:
                moved = True
        elif action == 1:
            old_x, old_y = tank.x, tank.y
            tank.move(Direction.DOWN, self.width, self.height)
            if self._check_tank_obstacle_collision(tank):
                tank.x, tank.y = old_x, old_y
            else:
                moved = True
        elif action == 2:
            old_x, old_y = tank.x, tank.y
            tank.move(Direction.LEFT, self.width, self.height)
            if self._check_tank_obstacle_collision(tank):
                tank.x, tank.y = old_x, old_y
            else:
                moved = True
        elif action == 3:
            old_x, old_y = tank.x, tank.y
            tank.move(Direction.RIGHT, self.width, self.height)
            if self._check_tank_obstacle_collision(tank):
                tank.x, tank.y = old_x, old_y
            else:
                moved = True
        elif action == 4:
            bullet = tank.fire()
            if bullet:
                self.bullets.append(bullet)
                self.events.append(
                    {"type": "fire", "tank_id": tank.tank_id, "position": (tank.x, tank.y), "hit": False}
                )
                self.fire_counters[tank.tank_id] = self.fire_counters.get(tank.tank_id, 0) + 1
            else:
                self.events.append({"type": "fire_cooldown", "tank_id": tank.tank_id})
        elif action == 5:
            self.idle_counters[tank.tank_id] = self.idle_counters.get(tank.tank_id, 0) + 1

        if moved:
            self.idle_counters[tank.tank_id] = 0
            self.blocked_move_counters[tank.tank_id] = 0
            self.events.append({"type": "move", "tank_id": tank.tank_id, "position": (tank.x, tank.y)})
        else:
            if action in [0, 1, 2, 3]:
                self.blocked_move_counters[tank.tank_id] = self.blocked_move_counters.get(tank.tank_id, 0) + 1
                self.events.append({"type": "move_blocked", "tank_id": tank.tank_id})

    def _check_tank_obstacle_collision(self, tank: Tank) -> bool:
        for obs in self.obstacles:
            if obs.alive and tank.collides_with(obs):
                return True
        return False

    def _update_tanks(self):
        for tank in self.tanks:
            if tank.alive:
                tank.update()

    def _update_bullets(self):
        for bullet in self.bullets:
            if bullet.alive:
                bullet.update(self.width, self.height)

    def _update_powerups(self):
        for powerup in self.powerups:
            if powerup.alive:
                powerup.update()

    def _check_collisions(self):
        hit_bullets = set()

        for bullet in self.bullets:
            if not bullet.alive:
                continue
            for tank in self.tanks:
                if not tank.alive or tank.tank_id == bullet.owner_id:
                    continue
                if bullet.collides_with(tank):
                    bullet.alive = False
                    hit_bullets.add(bullet.owner_id)
                    is_killed = tank.take_damage(bullet.damage)

                    owner_tank = self.tanks[bullet.owner_id]
                    owner_tank.hits += 1
                    owner_tank.damage_dealt += bullet.damage

                    self.events.append(
                        {
                            "type": "hit",
                            "attacker_id": bullet.owner_id,
                            "victim_id": tank.tank_id,
                            "damage": bullet.damage,
                            "killed": is_killed,
                        }
                    )
                    if is_killed:
                        owner_tank.kills += 1
                        self.events.append({"type": "kill", "killer_id": bullet.owner_id, "victim_id": tank.tank_id})
                    break

        for event in self.events:
            if event["type"] == "fire":
                event["hit"] = event["tank_id"] in hit_bullets

        for bullet in self.bullets:
            if not bullet.alive:
                continue
            for obs in self.obstacles:
                if not obs.alive:
                    continue
                if bullet.collides_with(obs):
                    bullet.alive = False
                    obs.take_damage(bullet.damage)
                    break

        for tank in self.tanks:
            if not tank.alive:
                continue
            for powerup in self.powerups:
                if not powerup.alive:
                    continue
                if tank.collides_with(powerup):
                    tank.apply_powerup(powerup.powerup_type)
                    powerup.alive = False
                    self.events.append(
                        {"type": "powerup", "tank_id": tank.tank_id, "powerup_type": powerup.powerup_type.name}
                    )

    def _spawn_powerups(self):
        self.powerup_spawn_timer -= 1
        if self.powerup_spawn_timer <= 0 and len(self.powerups) < 3:
            x, y = self.map_manager.get_random_powerup_location()
            powerup_type = random.choice(list(PowerUpType))
            self.powerups.append(PowerUp(x, y, powerup_type))
            self.powerup_spawn_timer = self.powerup_spawn_interval

    def _calculate_rewards(self) -> Dict[int, float]:
        """Dense reward shaping tuned to reduce corner-stuck behavior."""
        rewards = {i: 0.0 for i in range(len(self.tanks))}

        for event in self.events:
            if event["type"] == "hit":
                rewards[event["attacker_id"]] += 30.0
                rewards[event["victim_id"]] -= 20.0
            elif event["type"] == "kill":
                rewards[event["killer_id"]] += 150.0
                rewards[event["victim_id"]] -= 100.0
            elif event["type"] == "powerup":
                rewards[event["tank_id"]] += 10.0
            elif event["type"] == "fire":
                if not event.get("hit", False):
                    rewards[event["tank_id"]] -= 0.2
            elif event["type"] == "fire_cooldown":
                rewards[event["tank_id"]] -= 0.05
            elif event["type"] == "move":
                rewards[event["tank_id"]] += 0.4
            elif event["type"] == "move_blocked":
                rewards[event["tank_id"]] -= 1.2

        for tank in self.tanks:
            if not tank.alive:
                continue

            tank_id = tank.tank_id
            enemies = [t for t in self.tanks if t.alive and t.tank_id != tank_id]
            if not enemies:
                continue

            nearest_enemy = min(
                enemies,
                key=lambda e: ((e.x - tank.x) ** 2 + (e.y - tank.y) ** 2) ** 0.5,
            )
            current_dist = ((nearest_enemy.x - tank.x) ** 2 + (nearest_enemy.y - tank.y) ** 2) ** 0.5

            if tank_id in self.prev_enemy_distances:
                prev_dist = self.prev_enemy_distances[tank_id]
                if current_dist < prev_dist:
                    rewards[tank_id] += 1.0
                elif current_dist > prev_dist:
                    rewards[tank_id] -= 0.8
            self.prev_enemy_distances[tank_id] = current_dist

            if current_dist < 150:
                rewards[tank_id] += 0.8
            elif current_dist < 300:
                rewards[tank_id] += 0.4
            elif current_dist < 500:
                rewards[tank_id] += 0.1
            else:
                rewards[tank_id] -= 0.3

        for tank in self.tanks:
            if tank.alive:
                rewards[tank.tank_id] += 0.03

        for tank in self.tanks:
            if not tank.alive:
                continue

            tank_id = tank.tank_id
            idle_count = self.idle_counters.get(tank_id, 0)
            if idle_count > 8:
                rewards[tank_id] -= 0.15 * (idle_count - 8)

            blocked_streak = self.blocked_move_counters.get(tank_id, 0)
            if blocked_streak > 1:
                rewards[tank_id] -= 0.35 * (blocked_streak - 1)

            margin = 45
            near_left = tank.x <= margin
            near_right = tank.x >= (self.width - tank.width - margin)
            near_top = tank.y <= margin
            near_bottom = tank.y >= (self.height - tank.height - margin)
            if (near_left or near_right) and (near_top or near_bottom):
                rewards[tank_id] -= 0.4

        for tank in self.tanks:
            if not tank.alive:
                continue
            tank_id = tank.tank_id
            enemy_bullets = [b for b in self.bullets if b.alive and b.owner_id != tank_id]
            for bullet in enemy_bullets:
                dist = ((bullet.x - tank.x) ** 2 + (bullet.y - tank.y) ** 2) ** 0.5
                if dist < 50:
                    moved = any(e["type"] == "move" and e["tank_id"] == tank_id for e in self.events)
                    if moved:
                        rewards[tank_id] += 0.8

        for tank in self.tanks:
            if not tank.alive:
                continue
            tank_id = tank.tank_id
            near_cover = False
            for obs in self.obstacles:
                if not obs.alive:
                    continue
                dist = ((obs.x - tank.x) ** 2 + (obs.y - tank.y) ** 2) ** 0.5
                if dist < 100:
                    near_cover = True
                    break
            if near_cover:
                rewards[tank_id] += 0.1

        # 7) Terminal bonus/penalty to encourage decisive winning behavior
        alive_tanks = [t for t in self.tanks if t.alive]
        terminal = (self.step_count >= self.max_steps) or (len(alive_tanks) <= 1)
        if terminal:
            winner_id = None
            if len(alive_tanks) == 1:
                winner_id = alive_tanks[0].tank_id
            elif len(alive_tanks) > 1:
                winner_id = max(alive_tanks, key=lambda t: t.hp).tank_id

            if winner_id is not None:
                for tank in self.tanks:
                    if tank.tank_id == winner_id:
                        rewards[tank.tank_id] += 40.0
                    else:
                        rewards[tank.tank_id] -= 40.0

        return rewards

    def _check_game_over(self) -> bool:
        if self.step_count >= self.max_steps:
            self.game_over = True
            alive_tanks = [t for t in self.tanks if t.alive]
            if alive_tanks:
                self.winner = max(alive_tanks, key=lambda t: t.hp).tank_id
            return True

        alive_tanks = [t for t in self.tanks if t.alive]
        if len(alive_tanks) <= 1:
            self.game_over = True
            if alive_tanks:
                self.winner = alive_tanks[0].tank_id
            return True
        return False

    def get_state(self) -> Dict:
        state = {"tanks": [], "bullets": [], "powerups": [], "obstacles": [], "step": self.step_count, "max_steps": self.max_steps}

        for tank in self.tanks:
            state["tanks"].append(
                {
                    "id": tank.tank_id,
                    "team": tank.team,
                    "x": tank.x,
                    "y": tank.y,
                    "direction": tank.direction.value,
                    "hp": tank.hp,
                    "max_hp": tank.max_hp,
                    "alive": tank.alive,
                    "has_shield": tank.has_shield,
                    "speed_boost": tank.speed_boost,
                    "power_boost": tank.power_boost,
                }
            )

        for bullet in self.bullets:
            if bullet.alive:
                state["bullets"].append({"x": bullet.x, "y": bullet.y, "vx": bullet.vx, "vy": bullet.vy, "owner_id": bullet.owner_id})

        for powerup in self.powerups:
            if powerup.alive:
                state["powerups"].append({"x": powerup.x, "y": powerup.y, "type": powerup.powerup_type.value})

        for obs in self.obstacles:
            if obs.alive:
                state["obstacles"].append(
                    {"x": obs.x, "y": obs.y, "width": obs.width, "height": obs.height, "destructible": obs.destructible}
                )

        return state

    def get_observation(self, tank_id: int) -> np.ndarray:
        if tank_id >= len(self.tanks):
            return np.zeros(50, dtype=np.float32)

        tank = self.tanks[tank_id]
        obs = [
            tank.x / self.width,
            tank.y / self.height,
            tank.direction.value / 3.0,
            tank.hp / tank.max_hp,
            1.0 if tank.has_shield else 0.0,
            1.0 if tank.power_boost else 0.0,
        ]

        enemies = [t for t in self.tanks if t.alive and t.tank_id != tank_id]
        if enemies:
            nearest_enemy = min(enemies, key=lambda e: ((e.x - tank.x) ** 2 + (e.y - tank.y) ** 2) ** 0.5)
            obs.extend(
                [
                    (nearest_enemy.x - tank.x) / self.width,
                    (nearest_enemy.y - tank.y) / self.height,
                    nearest_enemy.hp / nearest_enemy.max_hp,
                    nearest_enemy.direction.value / 3.0,
                ]
            )
        else:
            obs.extend([0.0, 0.0, 0.0, 0.0])

        enemy_bullets = [b for b in self.bullets if b.alive and b.owner_id != tank_id]
        if enemy_bullets:
            nearest_bullet = min(enemy_bullets, key=lambda b: ((b.x - tank.x) ** 2 + (b.y - tank.y) ** 2) ** 0.5)
            obs.extend([(nearest_bullet.x - tank.x) / self.width, (nearest_bullet.y - tank.y) / self.height, 1.0])
        else:
            obs.extend([0.0, 0.0, 0.0])

        if self.powerups:
            alive_powerups = [p for p in self.powerups if p.alive]
            nearest_powerup = (
                min(alive_powerups, key=lambda p: ((p.x - tank.x) ** 2 + (p.y - tank.y) ** 2) ** 0.5)
                if alive_powerups
                else None
            )
            if nearest_powerup is not None:
                obs.extend(
                    [
                        (nearest_powerup.x - tank.x) / self.width,
                        (nearest_powerup.y - tank.y) / self.height,
                        nearest_powerup.powerup_type.value / 2.0,
                    ]
                )
            else:
                obs.extend([0.0, 0.0, 0.0])
        else:
            obs.extend([0.0, 0.0, 0.0])

        while len(obs) < 50:
            obs.append(0.0)
        return np.array(obs[:50], dtype=np.float32)
