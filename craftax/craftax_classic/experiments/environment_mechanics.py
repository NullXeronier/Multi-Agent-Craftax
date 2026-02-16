"""
Environment Mechanics Module for Multi-Agent Craftax

This module implements the core mechanics described in the paper:
- Game Objective: Tracking 22 achievements
- Observations and Actions: Multi-agent observations with player info
- Rewards: Achievement rewards + health preservation
- Player Constraints: Prevent duplicate resource acquisition
- Mob Logic: Nearest player targeting
- Measuring Tool Use: Track block placements by agent
"""

from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional
import jax
import jax.numpy as jnp
from jax import lax
import chex

from craftax.craftax_classic.constants import Achievement, BlockType
from craftax.craftax_classic.envs.craftax_state import EnvState, EnvParams, StaticEnvParams


@dataclass
class ToolUsageMetrics:
    """Metrics for tool usage tracking"""
    # Dictionary: agent_id -> number of times used own crafting table
    own_crafting_table_uses: Dict[int, int]
    # Dictionary: agent_id -> number of times used other's crafting table
    other_crafting_table_uses: Dict[int, int]
    # Dictionary: agent_id -> number of times used own furnace
    own_furnace_uses: Dict[int, int]
    # Dictionary: agent_id -> number of times used other's furnace
    other_furnace_uses: Dict[int, int]
    # Dictionary: (agent_id, agent_id) -> which blocks are placed by which agent
    block_placer_map: Dict[Tuple[int, int], int]


@dataclass
class GameObjective:
    """Game Objective tracking and validation"""
    
    NUM_ACHIEVEMENTS = 22
    
    ACHIEVEMENTS = [
        "WakeUp",           # 0
        "CollectWood",      # 1
        "PlaceTable",       # 2
        "CollectSapling",   # 3
        "CollectDrink",     # 4
        "MakeWoodSword",    # 5
        "MakeWoodPickaxe",  # 6
        "PlacePlant",       # 7
        "EatPlant",         # 8
        "EatCow",           # 9
        "CollectStone",     # 10
        "PlaceStone",       # 11
        "DefeatZombie",     # 12
        "DefeatSkeleton",   # 13
        "MakeStonePickaxe", # 14
        "MakeStoneSword",   # 15
        "PlaceFurnace",     # 16
        "CollectCoal",      # 17
        "CollectIron",      # 18
        "MakeIronPickaxe",  # 19
        "MakeIronSword",    # 20
        "CollectDiamond",   # 21
    ]
    
    @staticmethod
    def count_completed_achievements(achievements: jnp.ndarray) -> jnp.ndarray:
        """
        Count the number of completed achievements for each agent.
        
        Args:
            achievements: (num_agents, num_achievements) boolean array
        
        Returns:
            (num_agents,) array with count of completed achievements per agent
        """
        return jnp.sum(achievements, axis=-1)
    
    @staticmethod
    def is_game_over_by_health(player_health: jnp.ndarray, god_mode: bool = False) -> bool:
        """
        Check if any player has health <= 0 (game over condition)
        
        Args:
            player_health: (num_agents,) array of health values
            god_mode: If True, ignore health checks
        
        Returns:
            Boolean indicating if game should be over
        """
        if god_mode:
            return False
        return jnp.any(player_health <= 0)
    
    @staticmethod
    def validate_survival_constraints(state: EnvState, god_mode: bool = False) -> jnp.ndarray:
        """
        Validate that agents maintain positive health and intrinsics.
        
        Args:
            state: Environment state
            god_mode: If True, disable constraint checks
        
        Returns:
            Boolean array indicating which agents are still alive
        """
        if god_mode:
            return jnp.ones(len(state.player_health), dtype=bool)
        
        # Agents need positive health, food, and drink
        health_check = state.player_health > 0
        food_check = state.player_food > 0
        drink_check = state.player_drink > 0
        
        return health_check & food_check & drink_check


@dataclass
class PlayerConstraints:
    """Implementation of player action conflict resolution"""
    
    @staticmethod
    def resolve_block_placement_conflicts(
        state: EnvState,
        actions: jnp.ndarray,
        num_players: int,
        map_size: Tuple[int, int] = (64, 64)
    ) -> Tuple[jnp.ndarray, Dict[Tuple[int, int], int]]:
        """
        Resolve conflicts when multiple players try to place blocks on the same space.
        
        When two or more players attempt to place a block or perform DO action on
        the same space during the same timestep, one random player completes the
        action while others' actions are ignored.
        
        Args:
            state: Current environment state
            actions: (num_players,) action array
            num_players: Number of agents
            map_size: Size of the game map
        
        Returns:
            Tuple of (modified_actions, block_placer_map)
            - modified_actions: Actions with conflicts resolved
            - block_placer_map: Dict mapping (x, y) to agent_id who placed the block
        """
        block_placer_map = {}
        modified_actions = actions.copy()
        
        # Identify all block placement attempts
        placement_positions = {}  # position -> list of [agent_id, action]
        
        for agent_id in range(num_players):
            action = actions[agent_id]
            x, y = state.player_position[agent_id]
            position = (int(x), int(y))
            
            # Check if action is a placement action (DO action or specific crafting actions)
            IS_PLACEMENT_ACTION = (action == 17 or  # DO action (assuming index 17)
                                 action == 10 or  # PlaceTable (assuming)
                                 action == 11 or  # PlaceStone (assuming)
                                 action == 16)   # PlaceFurnace (assuming)
            
            if IS_PLACEMENT_ACTION:
                if position not in placement_positions:
                    placement_positions[position] = []
                placement_positions[position].append(agent_id)
        
        # Resolve conflicts: keep only one agent's placement per position
        for position, agent_ids in placement_positions.items():
            if len(agent_ids) > 1:
                # Randomly select one agent to complete the action
                key = jax.random.PRNGKey(hash(position) % 2**32)
                selected_agent = jax.random.choice(key, jnp.array(agent_ids))
                
                # Disable action for all other agents
                for agent_id in agent_ids:
                    if agent_id != selected_agent:
                        modified_actions = modified_actions.at[agent_id].set(0)  # NOOP
                
                # Record who placed the block
                block_placer_map[position] = int(selected_agent)
        
        return modified_actions, block_placer_map


@dataclass
class RewardSystem:
    """Multi-agent reward calculation system"""
    
    @staticmethod
    def calculate_achievement_reward(
        new_achievements: jnp.ndarray,
        old_achievements: jnp.ndarray,
        achievement_weights: Optional[jnp.ndarray] = None
    ) -> jnp.ndarray:
        """
        Calculate +1 reward for each newly completed achievement.
        
        Args:
            new_achievements: (num_agents, num_achievements) boolean array
            old_achievements: (num_agents, num_achievements) boolean array
            achievement_weights: Optional weights for different achievements
        
        Returns:
            (num_agents,) array of achievement rewards
        """
        # Find newly completed achievements (transition from False to True)
        newly_completed = new_achievements & ~old_achievements
        
        if achievement_weights is not None:
            # Weighted reward
            reward = jnp.sum(newly_completed * achievement_weights, axis=-1)
        else:
            # Base reward: +1 per new achievement
            reward = jnp.sum(newly_completed, axis=-1).astype(jnp.float32)
        
        return reward
    
    @staticmethod
    def calculate_health_preservation_reward(
        health_delta: jnp.ndarray,
        health_weight: float = 0.1
    ) -> jnp.ndarray:
        """
        Calculate reward to encourage health preservation.
        
        Formula: +0.1 × Δhealth (where Δhealth is change in health)
        
        Args:
            health_delta: (num_agents,) change in health per agent
            health_weight: Weight for health preservation (default 0.1)
        
        Returns:
            (num_agents,) array of health preservation rewards
        """
        return health_weight * health_delta
    
    @staticmethod
    def calculate_total_reward(
        achievement_reward: jnp.ndarray,
        health_reward: jnp.ndarray
    ) -> jnp.ndarray:
        """
        Combine achievement and health preservation rewards.
        
        Args:
            achievement_reward: (num_agents,) achievement rewards
            health_reward: (num_agents,) health preservation rewards
        
        Returns:
            (num_agents,) total rewards
        """
        return achievement_reward + health_reward


@dataclass
class MobLogic:
    """Multi-agent aware mob behavior"""
    
    @staticmethod
    def get_nearest_player(
        mob_position: jnp.ndarray,
        player_positions: jnp.ndarray
    ) -> int:
        """
        Determine the nearest player to a mob.
        
        Args:
            mob_position: (2,) position array [x, y]
            player_positions: (num_agents, 2) array of player positions
        
        Returns:
            Index of nearest player
        """
        # Calculate distance to each player
        distances = jnp.linalg.norm(
            player_positions - mob_position[None, :],
            axis=-1
        )
        return jnp.argmin(distances)
    
    @staticmethod
    def update_mob_target(
        mob_position: jnp.ndarray,
        player_positions: jnp.ndarray,
        mob_despawn_distance: float = 14.0
    ) -> Tuple[jnp.ndarray, int]:
        """
        Update mob behavior to target nearest player within despawn distance.
        
        Args:
            mob_position: (2,) position array
            player_positions: (num_agents, 2) array of player positions
            mob_despawn_distance: Distance beyond which mob despawns
        
        Returns:
            Tuple of (updated_mob_position, target_player_id)
        """
        nearest_player_idx = MobLogic.get_nearest_player(
            mob_position, player_positions
        )
        nearest_distance = jnp.linalg.norm(
            player_positions[nearest_player_idx] - mob_position
        )
        
        # Despawn if too far
        should_despawn = nearest_distance > mob_despawn_distance
        
        return mob_position, lax.select(
            should_despawn,
            -1,  # Indicate despawn
            nearest_player_idx
        )


@dataclass
class ToolUseMeasurement:
    """Track and measure tool usage patterns"""
    
    @staticmethod
    def initialize_tool_tracking() -> ToolUsageMetrics:
        """Initialize tool usage tracking data structure"""
        return ToolUsageMetrics(
            own_crafting_table_uses={},
            other_crafting_table_uses={},
            own_furnace_uses={},
            other_furnace_uses={},
            block_placer_map={}
        )
    
    @staticmethod
    def record_crafting_table_use(
        metrics: ToolUsageMetrics,
        agent_id: int,
        table_placer_id: int
    ) -> ToolUsageMetrics:
        """
        Record when an agent uses a crafting table.
        
        Args:
            metrics: Current tool usage metrics
            agent_id: ID of agent using the table
            table_placer_id: ID of agent who placed the table
        
        Returns:
            Updated metrics
        """
        if agent_id == table_placer_id:
            # Using own crafting table
            if agent_id not in metrics.own_crafting_table_uses:
                metrics.own_crafting_table_uses[agent_id] = 0
            metrics.own_crafting_table_uses[agent_id] += 1
        else:
            # Using other's crafting table
            if agent_id not in metrics.other_crafting_table_uses:
                metrics.other_crafting_table_uses[agent_id] = 0
            metrics.other_crafting_table_uses[agent_id] += 1
        
        return metrics
    
    @staticmethod
    def analyze_tool_usage(
        metrics: ToolUsageMetrics,
        num_agents: int
    ) -> Dict[str, float]:
        """
        Analyze and summarize tool usage statistics.
        
        Returns percentage of time agents use others' tools.
        Paper finding: Agents use tools crafted by other agents 90% of the time.
        
        Args:
            metrics: Tool usage metrics
            num_agents: Total number of agents
        
        Returns:
            Dictionary with analysis results
        """
        results = {
            "total_crafting_table_uses": 0,
            "total_own_table_uses": 0,
            "total_other_table_uses": 0,
            "percentage_using_others_tables": 0.0,
            "total_furnace_uses": 0,
            "total_own_furnace_uses": 0,
            "total_other_furnace_uses": 0,
            "percentage_using_others_furnaces": 0.0,
        }
        
        # Analyze crafting table usage
        own_uses = sum(metrics.own_crafting_table_uses.values())
        other_uses = sum(metrics.other_crafting_table_uses.values())
        total_table_uses = own_uses + other_uses
        
        results["total_crafting_table_uses"] = total_table_uses
        results["total_own_table_uses"] = own_uses
        results["total_other_table_uses"] = other_uses
        
        if total_table_uses > 0:
            results["percentage_using_others_tables"] = (
                other_uses / total_table_uses * 100
            )
        
        # Analyze furnace usage
        own_furnace_uses = sum(metrics.own_furnace_uses.values())
        other_furnace_uses = sum(metrics.other_furnace_uses.values())
        total_furnace_uses = own_furnace_uses + other_furnace_uses
        
        results["total_furnace_uses"] = total_furnace_uses
        results["total_own_furnace_uses"] = own_furnace_uses
        results["total_other_furnace_uses"] = other_furnace_uses
        
        if total_furnace_uses > 0:
            results["percentage_using_others_furnaces"] = (
                other_furnace_uses / total_furnace_uses * 100
            )
        
        return results


@dataclass
class ObservationAugmentation:
    """Augment observations with multi-agent information"""
    
    @staticmethod
    def get_player_data_obs_shape(num_players: int) -> Tuple[int, int]:
        """
        Returns the observation shape for observing other players.
        
        According to the appendix: for each other player within view:
        - One-hot 7×9 map with player position
        - Inventory (12 items)
        - Intrinsics (5: health, food, drink, energy, direction)
        - Direction (4-dim one-hot)
        
        Returns:
            (num_players - 1, obs_size) shape
        """
        map_size = 7 * 9
        inventory = 12
        intrinsics = 5
        directions = 4
        obs_size = map_size + inventory + intrinsics + directions
        
        return (num_players - 1, obs_size)
    
    @staticmethod
    def augment_observation_with_other_players(
        base_observation: jnp.ndarray,
        state: EnvState,
        agent_id: int,
        num_players: int,
        obs_range: int = 7
    ) -> jnp.ndarray:
        """
        Augment base observation with information about other players within view.
        
        Args:
            base_observation: Base observation from environment
            state: Current environment state
            agent_id: ID of agent receiving observation
            num_players: Total number of agents
            obs_range: Range within which to observe other players
        
        Returns:
            Augmented observation including other player information
        """
        agent_pos = state.player_position[agent_id]
        
        other_player_obs = []
        for other_id in range(num_players):
            if other_id == agent_id:
                continue
            
            other_pos = state.player_position[other_id]
            distance = jnp.linalg.norm(agent_pos - other_pos)
            
            # Only include if within observation range
            if distance <= obs_range:
                # Placeholder: In full implementation, encode:
                # - Map with other player position
                # - Other player's inventory
                # - Other player's intrinsics
                # - Other player's direction
                obs_vector = jnp.zeros(7 * 9 + 12 + 5 + 4)
                other_player_obs.append(obs_vector)
        
        # Pad with zeros if fewer than (num_players - 1) visible players
        while len(other_player_obs) < num_players - 1:
            other_player_obs.append(
                jnp.zeros(7 * 9 + 12 + 5 + 4)
            )
        
        other_player_array = jnp.stack(other_player_obs)
        
        return (base_observation, other_player_array)
