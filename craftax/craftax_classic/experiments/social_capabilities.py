"""
Social Capabilities Measurement Module for Multi-Agent Craftax

This module implements the experimental logic for measuring:
1. Social Learning (Cultural Transmission Score)
2. Emergent Collaborative Tool Use
3. Cooperation and Competition effects
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import jax
import jax.numpy as jnp
from jax import lax
import numpy as np
import chex

from craftax.craftax_classic.envs.craftax_state import EnvState, EnvParams, StaticEnvParams


@dataclass
class SocialLearningMetrics:
    """Metrics for measuring social learning capabilities"""
    
    # Scores for different training scenarios
    A_full: float = 0.0  # Agent score trained with expert fully visible
    A_solo: float = 0.0  # Agent score trained alone
    A_half: float = 0.0  # Agent score with expert visible 50% of episode
    E: float = 0.0       # Expert performance
    
    # Cultural Transmission Score (lower is better performance from social learning)
    cultural_transmission_score: float = 0.0
    
    # Raw episode data
    full_expert_episodes: List[Dict] = field(default_factory=list)
    solo_episodes: List[Dict] = field(default_factory=list)
    half_expert_episodes: List[Dict] = field(default_factory=list)
    expert_episodes: List[Dict] = field(default_factory=list)


@dataclass
class ToolUsageAnalysis:
    """Analysis of collaborative tool use patterns"""
    
    # Tool usage statistics
    percent_using_others_tables: float = 0.0  # Expected ~90%
    percent_using_others_furnaces: float = 0.0
    
    # Performance comparison
    single_agent_mean_achievements: float = 0.0
    multi_agent_mean_achievements: float = 0.0
    performance_improvement: float = 0.0  # Multi-agent vs single-agent
    
    # Tool availability impact
    agents_with_access_to_others_tools: int = 0
    agents_using_others_tools: int = 0
    
    # Detailed tracking
    episode_data: List[Dict] = field(default_factory=list)


@dataclass
class CooperationCompetitionMetrics:
    """Metrics for cooperation vs competition analysis"""
    
    # Scenario results
    baseline_achievements: float = 0.0          # Independent rewards
    cooperative_achievements: float = 0.0      # Shared reward
    competitive_achievements: float = 0.0      # Attack rewards
    proximity_bonus_achievements: float = 0.0  # Proximity-based rewards
    
    # Proximity analysis (fraction of time players within view)
    baseline_proximity: float = 0.0
    cooperative_proximity: float = 0.0
    competitive_proximity: float = 0.0
    proximity_bonus_proximity: float = 0.0
    
    # Episode details
    episode_metrics: List[Dict] = field(default_factory=list)


class SocialLearning:
    """
    Implements social learning evaluation based on Bhoopchand et al. (2023).
    
    Cultural Transmission Score formula:
    CT = 1/2 × (A_full - A_solo)/E + 1/2 × (A_half - A_solo)/E
    
    Where:
    - A_full = performance with expert visible throughout
    - A_solo = performance without expert
    - A_half = performance with expert visible first 50 timesteps only
    - E = expert performance
    
    Higher CT indicates better social learning ability.
    """
    
    @staticmethod
    def calculate_cultural_transmission_score(
        a_full: float,
        a_solo: float,
        a_half: float,
        expert_performance: float
    ) -> float:
        """
        Calculate the Cultural Transmission (CT) Score.
        
        Args:
            a_full: Mean achievement score with expert fully visible
            a_solo: Mean achievement score without expert
            a_half: Mean achievement score with expert visible for 50% of episode
            expert_performance: Mean achievement score of expert
        
        Returns:
            Cultural Transmission Score (positive = better social learning)
        """
        if expert_performance == 0:
            return 0.0
        
        term1 = (a_full - a_solo) / expert_performance
        term2 = (a_half - a_solo) / expert_performance
        
        ct_score = 0.5 * term1 + 0.5 * term2
        return ct_score
    
    @staticmethod
    def setup_expert_visibility_timeline(
        episode_length: int,
        expert_visible_until: Optional[int] = None
    ) -> jnp.ndarray:
        """
        Create a visibility mask for expert across episode timeline.
        
        Args:
            episode_length: Total timesteps in episode
            expert_visible_until: Timestep after which expert becomes invisible
                                 (None = visible throughout)
        
        Returns:
            Boolean array of shape (episode_length,) indicating expert visibility
        """
        if expert_visible_until is None:
            return jnp.ones(episode_length, dtype=bool)
        
        visibility = jnp.arange(episode_length) < expert_visible_until
        return visibility
    
    @staticmethod
    def create_expert_observability_mask(
        episode_length: int,
        visibility_timeline: jnp.ndarray
    ) -> jnp.ndarray:
        """
        Create masks for different expert visibility scenarios during training.
        
        Scenarios:
        1. Full: Expert visible throughout entire episode
        2. Half: Expert visible only for first 50 timesteps
        3. Solo: Expert not visible at all
        
        Args:
            episode_length: Number of timesteps per episode
            visibility_timeline: Boolean array of expert visibility per timestep
        
        Returns:
            Dictionary of visibility masks for different scenarios
        """
        return {
            'full': jnp.ones(episode_length, dtype=bool),
            'half': jnp.arange(episode_length) < (episode_length // 2),
            'solo': jnp.zeros(episode_length, dtype=bool),
        }
    
    @staticmethod
    def measure_learning_benefit(
        scores_with_expert: jnp.ndarray,
        scores_without_expert: jnp.ndarray,
        expert_scores: jnp.ndarray
    ) -> Dict[str, float]:
        """
        Measure whether agents benefit from learning via expert observation.
        
        Args:
            scores_with_expert: (num_episodes,) agent scores with expert visible
            scores_without_expert: (num_episodes,) agent scores without expert
            expert_scores: (num_episodes,) expert performance per episode
        
        Returns:
            Dictionary with learning benefit metrics
        """
        mean_with_expert = jnp.mean(scores_with_expert)
        mean_without_expert = jnp.mean(scores_without_expert)
        mean_expert = jnp.mean(expert_scores)
        
        return {
            "mean_with_expert": float(mean_with_expert),
            "mean_without_expert": float(mean_without_expert),
            "mean_expert": float(mean_expert),
            "improvement_percentage": float(
                (mean_with_expert - mean_without_expert) / mean_without_expert * 100
                if mean_without_expert > 0 else 0.0
            ),
            "expert_superiority": float(
                mean_expert / mean_without_expert
                if mean_without_expert > 0 else 0.0
            ),
        }
    
    @staticmethod
    def detect_skill_transfer(
        agent_achievements_before: jnp.ndarray,
        agent_achievements_after_expert: jnp.ndarray,
        expert_achievements: jnp.ndarray,
    ) -> Dict[str, float]:
        """
        Detect evidence of skill transfer from expert to agent.
        
        Looks for:
        - New achievements completed after observing expert
        - Increase in performance on expert's strong achievements
        
        Args:
            agent_achievements_before: (num_agents, num_achievements) before observing expert
            agent_achievements_after_expert: (num_agents, num_achievements) after observing expert
            expert_achievements: (num_achievements,) expert's achievements
        
        Returns:
            Dictionary with transfer metrics
        """
        new_achievements = (
            agent_achievements_after_expert & ~agent_achievements_before
        )
        transfer_achievements = new_achievements & expert_achievements[None, :]
        
        num_new = jnp.sum(new_achievements, axis=-1)
        num_transferred = jnp.sum(transfer_achievements, axis=-1)
        
        return {
            "num_new_achievements_per_agent": jnp.mean(num_new),
            "num_transferred_achievements_per_agent": jnp.mean(num_transferred),
            "transfer_ratio": float(
                jnp.sum(num_transferred) / jnp.sum(num_new)
                if jnp.sum(num_new) > 0 else 0.0
            ),
        }


class EmergentToolUse:
    """
    Measures emergent collaborative tool use patterns.
    
    Key finding from paper: Agents use tools crafted by other agents 90% of the time.
    """
    
    @staticmethod
    def compare_single_vs_multi_agent_performance(
        single_agent_scores: jnp.ndarray,
        multi_agent_scores: jnp.ndarray,
        multi_agent_episode_data: Optional[List[Dict]] = None
    ) -> Dict[str, float]:
        """
        Compare performance between single and multi-agent scenarios.
        
        Args:
            single_agent_scores: (num_episodes,) scores in single-agent environment
            multi_agent_scores: (num_episodes,) scores in multi-agent environment
            multi_agent_episode_data: Optional detailed episode data for multi-agent runs
        
        Returns:
            Performance comparison metrics
        """
        return {
            "single_agent_mean": float(jnp.mean(single_agent_scores)),
            "single_agent_std": float(jnp.std(single_agent_scores)),
            "multi_agent_mean": float(jnp.mean(multi_agent_scores)),
            "multi_agent_std": float(jnp.std(multi_agent_scores)),
            "performance_improvement": float(
                (jnp.mean(multi_agent_scores) - jnp.mean(single_agent_scores)) /
                (jnp.mean(single_agent_scores) + 1e-6)
            ),
        }
    
    @staticmethod
    def analyze_tool_usage_patterns(
        own_tool_uses: Dict[int, int],
        other_tool_uses: Dict[int, int],
    ) -> Dict[str, float]:
        """
        Analyze patterns in how agents use tools.
        
        Expected finding: ~90% use tools from other agents
        
        Args:
            own_tool_uses: Dict mapping agent_id to count of own tool uses
            other_tool_uses: Dict mapping agent_id to count of other's tool uses
        
        Returns:
            Usage pattern analysis
        """
        total_own = sum(own_tool_uses.values())
        total_other = sum(other_tool_uses.values())
        total_uses = total_own + total_other
        
        if total_uses == 0:
            return {
                "percent_own_tools": 0.0,
                "percent_other_tools": 0.0,
                "collaboration_ratio": 0.0,
            }
        
        percent_own = (total_own / total_uses) * 100
        percent_other = (total_other / total_uses) * 100
        
        return {
            "percent_own_tools": percent_own,
            "percent_other_tools": percent_other,
            "collaboration_ratio": total_other / total_own if total_own > 0 else float('inf'),
            "total_tools_used": total_uses,
            "evidence_of_tool_sharing": percent_other > 80,  # Expect ~90%
        }
    
    @staticmethod
    def measure_tool_necessity(
        achievements_without_tool_access: jnp.ndarray,
        achievements_with_tool_access: jnp.ndarray,
        achievement_names: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """
        Measure how much tool access contributes to achievement completion.
        
        Args:
            achievements_without_tool_access: (num_agents, num_achievements)
            achievements_with_tool_access: (num_agents, num_achievements)
            achievement_names: Optional names of achievements
        
        Returns:
            Tool necessity analysis
        """
        newly_possible = (
            achievements_with_tool_access & ~achievements_without_tool_access
        )
        
        num_newly_possible = jnp.sum(newly_possible, axis=-1)
        
        return {
            "mean_achievements_unlocked_by_tools": float(jnp.mean(num_newly_possible)),
            "max_achievements_unlocked_by_tools": float(jnp.max(num_newly_possible)),
            "percent_achievements_requiring_tool_access": float(
                jnp.mean(newly_possible) / 22 * 100  # 22 total achievements
            ),
        }


class CooperationAndCompetition:
    """
    Measures effects of cooperative vs competitive incentives.
    
    Configurations tested:
    1. Baseline: Independent rewards
    2. Cooperative: Shared team reward
    3. Competitive: Attack bonuses, attack penalties
    4. Proximity-based: Bonus for maintaining proximity
    """
    
    @staticmethod
    def setup_reward_scenarios(num_agents: int) -> Dict[str, Dict]:
        """
        Define different reward configurations for cooperation/competition tests.
        
        Args:
            num_agents: Number of agents in environment
        
        Returns:
            Dictionary of reward configurations
        """
        return {
            'baseline': {
                'name': 'Independent Rewards',
                'shared_reward': False,
                'attack_bonus': 0.0,
                'attack_penalty': 0.0,
                'proximity_bonus': 0.0,
            },
            'cooperative': {
                'name': 'Shared Team Reward',
                'shared_reward': True,
                'attack_bonus': 0.0,
                'attack_penalty': 0.0,
                'proximity_bonus': 0.0,
            },
            'competitive': {
                'name': 'Competitive (Attack Enabled)',
                'shared_reward': False,
                'attack_bonus': 1.0,      # +1 for successful attack
                'attack_penalty': -0.5,   # -0.5 for being attacked
                'proximity_bonus': 0.0,
            },
            'proximity_bonus': {
                'name': 'Proximity Bonus',
                'shared_reward': False,
                'attack_bonus': 0.0,
                'attack_penalty': 0.0,
                'proximity_bonus_weight': 0.1,
            },
        }
    
    @staticmethod
    def calculate_proximity_bonus(
        player_positions: jnp.ndarray,
        obs_range: float = 7.0,
        bonus_weight: float = 0.1
    ) -> jnp.ndarray:
        """
        Calculate bonus reward for agents maintaining proximity.
        
        Args:
            player_positions: (num_agents, 2) array of player positions
            obs_range: Observation range within which agents can see each other
            bonus_weight: Weight for proximity bonus
        
        Returns:
            (num_agents,) array of proximity bonuses
        """
        num_agents = player_positions.shape[0]
        proximity_rewards = jnp.zeros(num_agents)
        
        for i in range(num_agents):
            for j in range(i + 1, num_agents):
                distance = jnp.linalg.norm(
                    player_positions[i] - player_positions[j]
                )
                # Give bonus if within observation range
                within_range = distance < obs_range
                bonus = lax.select(
                    within_range,
                    jnp.array(bonus_weight),
                    jnp.array(0.0)
                )
                proximity_rewards = (
                    proximity_rewards
                    .at[i].add(bonus)
                    .at[j].add(bonus)
                )
        
        return proximity_rewards / jnp.maximum(1, num_agents - 1)
    
    @staticmethod
    def measure_agent_proximity(
        player_positions: jnp.ndarray,
        obs_range: float = 7.0
    ) -> float:
        """
        Measure fraction of time agents are within view of each other.
        
        Args:
            player_positions: (num_agents, 2) positions
            obs_range: Observation range
        
        Returns:
            Fraction of agent pairs within observation range
        """
        num_agents = player_positions.shape[0]
        if num_agents < 2:
            return 0.0
        
        within_range_count = 0
        total_pairs = 0
        
        for i in range(num_agents):
            for j in range(i + 1, num_agents):
                distance = jnp.linalg.norm(
                    player_positions[i] - player_positions[j]
                )
                within_range_count += 1 if distance < obs_range else 0
                total_pairs += 1
        
        return within_range_count / total_pairs if total_pairs > 0 else 0.0
    
    @staticmethod
    def compare_scenarios(
        baseline_scores: jnp.ndarray,
        cooperative_scores: jnp.ndarray,
        competitive_scores: jnp.ndarray,
        proximity_bonus_scores: Optional[jnp.ndarray] = None,
        baseline_proximity: jnp.ndarray = None,
        cooperative_proximity: jnp.ndarray = None,
        competitive_proximity: jnp.ndarray = None,
        proximity_bonus_proximity: jnp.ndarray = None,
    ) -> CooperationCompetitionMetrics:
        """
        Compare performance across different cooperation/competition scenarios.
        
        Args:
            baseline_scores: (num_episodes,) achievement scores for baseline
            cooperative_scores: (num_episodes,) scores for cooperative setting
            competitive_scores: (num_episodes,) scores for competitive setting
            proximity_bonus_scores: Optional scores for proximity bonus setting
            baseline_proximity: (num_episodes,) proximity fractions for baseline
            cooperative_proximity: (num_episodes,) proximity fractions for cooperative
            competitive_proximity: (num_episodes,) proximity fractions for competitive
            proximity_bonus_proximity: (num_episodes,) proximity fractions for proximity bonus
        
        Returns:
            CompetitionCooperation metrics structure
        """
        metrics = CooperationCompetitionMetrics(
            baseline_achievements=float(jnp.mean(baseline_scores)),
            cooperative_achievements=float(jnp.mean(cooperative_scores)),
            competitive_achievements=float(jnp.mean(competitive_scores)),
        )
        
        if proximity_bonus_scores is not None:
            metrics.proximity_bonus_achievements = float(
                jnp.mean(proximity_bonus_scores)
            )
        
        if baseline_proximity is not None:
            metrics.baseline_proximity = float(jnp.mean(baseline_proximity))
        if cooperative_proximity is not None:
            metrics.cooperative_proximity = float(jnp.mean(cooperative_proximity))
        if competitive_proximity is not None:
            metrics.competitive_proximity = float(jnp.mean(competitive_proximity))
        if proximity_bonus_proximity is not None:
            metrics.proximity_bonus_proximity = float(jnp.mean(proximity_bonus_proximity))
        
        return metrics
    
    @staticmethod
    def analyze_cooperation_emergence(
        player_positions_history: List[jnp.ndarray],
        shared_targets: Optional[List[Tuple[int, int]]] = None,
        obs_range: float = 7.0
    ) -> Dict[str, float]:
        """
        Analyze evidence of emergent cooperation.
        
        Markers of cooperation:
        - Agents congregate around shared resources
        - Multiple agents attacking same enemy
        - Coordinated movement patterns
        
        Args:
            player_positions_history: List of position arrays per timestep
            shared_targets: Optional list of shared target positions
            obs_range: Observation range
        
        Returns:
            Dictionary with cooperation emergence metrics
        """
        # Calculate proximity trends
        proximity_fraction_by_timestep = []
        for positions in player_positions_history:
            proximity = CooperationAndCompetition.measure_agent_proximity(
                positions, obs_range
            )
            proximity_fraction_by_timestep.append(proximity)
        
        return {
            "mean_proximity": float(np.mean(proximity_fraction_by_timestep)),
            "std_proximity": float(np.std(proximity_fraction_by_timestep)),
            "proximity_trend": float(
                np.polyfit(
                    range(len(proximity_fraction_by_timestep)),
                    proximity_fraction_by_timestep,
                    1
                )[0]
            ),  # Slope of proximity over time
            "evidence_of_congregation": float(
                np.mean(proximity_fraction_by_timestep) > 0.5
            ),
        }
