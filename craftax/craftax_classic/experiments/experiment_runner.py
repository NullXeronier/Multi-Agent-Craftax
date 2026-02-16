"""
Experiment Runner Module for Multi-Agent Craftax

This module orchestrates the complete experimental pipeline:
- Experiment setup and configuration
- Running individual experiment scenarios
- Collecting and aggregating results
- Generating experiment reports
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple, Callable, Optional, Any
from enum import Enum
import json
from datetime import datetime
import jax
import jax.numpy as jnp
import numpy as np
from functools import partial

from craftax.craftax_classic.envs.craftax_state import EnvState, EnvParams, StaticEnvParams
from craftax.craftax_classic.experiments.environment_mechanics import (
    GameObjective, PlayerConstraints, RewardSystem, MobLogic, ToolUseMeasurement,
    ToolUsageMetrics, ObservationAugmentation
)
from craftax.craftax_classic.experiments.social_capabilities import (
    SocialLearning, EmergentToolUse, CooperationAndCompetition,
    SocialLearningMetrics, ToolUsageAnalysis, CooperationCompetitionMetrics
)


class ExperimentType(Enum):
    """Types of experiments to run"""
    SOCIAL_LEARNING = "social_learning"
    TOOL_USAGE = "tool_usage"
    COOPERATION_COMPETITION = "cooperation_competition"
    BASELINE = "baseline"


@dataclass
class ExperimentConfig:
    """Configuration for multi-agent experiment"""
    
    # Basic setup
    num_agents: int = 4
    num_episodes: int = 100
    max_timesteps: int = 10000
    seed: int = 42
    
    # Environment parameters
    map_size: Tuple[int, int] = (64, 64)
    mob_despawn_distance: float = 14.0
    god_mode: bool = False
    
    # Experiment type
    experiment_type: ExperimentType = ExperimentType.SOCIAL_LEARNING
    
    # Social learning specific
    num_expert_episodes: int = 1000
    expert_visibility_schedule: Optional[Dict[str, int]] = None
    
    # Reward configuration
    achievement_reward: float = 1.0
    health_reward_weight: float = 0.1
    shared_reward: bool = False
    attack_bonus: float = 0.0
    attack_penalty: float = 0.0
    proximity_bonus_weight: float = 0.0
    
    # Data collection
    save_interval: int = 10  # Save results every N episodes
    track_tool_usage: bool = True
    track_proximity: bool = True
    verbose: bool = True


@dataclass
class EpisodeResult:
    """Results from a single episode"""
    
    episode_id: int
    scenario: str
    
    # Performance metrics
    total_achievements: int
    achievements_per_agent: jnp.ndarray  # (num_agents,)
    avg_health: float
    final_health: jnp.ndarray  # (num_agents,)
    agent_survival: jnp.ndarray  # (num_agents,) boolean
    
    # Tool usage (if tracked)
    tool_usage_metrics: Optional[Dict] = None
    
    # Proximity metrics (if tracked)
    agent_proximity_history: Optional[List[float]] = None
    mean_proximity: Optional[float] = None
    
    # Rewards
    total_reward: float
    reward_per_agent: jnp.ndarray  # (num_agents,)
    achievement_reward: float
    health_reward: float
    
    # Metadata
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class ExperimentResults:
    """Aggregated results from experiment"""
    
    config: ExperimentConfig
    experiment_type: ExperimentType
    
    # Social learning results
    social_learning_metrics: Optional[SocialLearningMetrics] = None
    
    # Tool usage results
    tool_usage_results: Optional[ToolUsageAnalysis] = None
    
    # Cooperation/competition results
    cooperation_competition_results: Optional[CooperationCompetitionMetrics] = None
    
    # Episode-level results
    episode_results: List[EpisodeResult] = field(default_factory=list)
    
    # Aggregate statistics
    mean_achievements: float = 0.0
    std_achievements: float = 0.0
    mean_survival_rate: float = 0.0
    mean_episode_reward: float = 0.0
    
    # Metadata
    start_time: str = field(default_factory=lambda: datetime.now().isoformat())
    end_time: Optional[str] = None
    duration_seconds: Optional[float] = None


class ExperimentRunner:
    """Main experiment execution orchestrator"""
    
    def __init__(self, config: ExperimentConfig):
        """
        Initialize experiment runner.
        
        Args:
            config: Experiment configuration
        """
        self.config = config
        self.key = jax.random.PRNGKey(config.seed)
        self.reward_system = RewardSystem()
        self.game_objective = GameObjective()
        self.social_learning = SocialLearning()
        self.tool_use = EmergentToolUse()
        self.coop_comp = CooperationAndCompetition()
        
    def run_experiment(self) -> ExperimentResults:
        """
        Execute the full experiment pipeline.
        
        Returns:
            Aggregated experiment results
        """
        if self.config.verbose:
            print(f"Starting {self.config.experiment_type.value} experiment...")
            print(f"Config: {asdict(self.config)}")
        
        start_time = datetime.now()
        
        # Route to appropriate experiment
        if self.config.experiment_type == ExperimentType.SOCIAL_LEARNING:
            results = self._run_social_learning_experiment()
        elif self.config.experiment_type == ExperimentType.TOOL_USAGE:
            results = self._run_tool_usage_experiment()
        elif self.config.experiment_type == ExperimentType.COOPERATION_COMPETITION:
            results = self._run_cooperation_competition_experiment()
        else:
            results = self._run_baseline_experiment()
        
        # Compute aggregate stats
        results = self._compute_aggregate_statistics(results)
        
        # Add timing info
        results.end_time = datetime.now().isoformat()
        results.duration_seconds = (datetime.now() - start_time).total_seconds()
        
        if self.config.verbose:
            print(f"Experiment completed in {results.duration_seconds:.1f} seconds")
            self._print_summary(results)
        
        return results
    
    def _run_baseline_experiment(self) -> ExperimentResults:
        """Run baseline experiment with independent agent training."""
        results = ExperimentResults(
            config=self.config,
            experiment_type=ExperimentType.BASELINE
        )
        
        for episode_id in range(self.config.num_episodes):
            self.key, subkey = jax.random.split(self.key)
            
            # Simulate episode
            episode_result = self._simulate_multi_agent_episode(
                subkey, episode_id, scenario="baseline"
            )
            results.episode_results.append(episode_result)
            
            if self.config.verbose and (episode_id + 1) % self.config.save_interval == 0:
                print(f"Completed {episode_id + 1}/{self.config.num_episodes} episodes")
        
        return results
    
    def _run_social_learning_experiment(self) -> ExperimentResults:
        """
        Run social learning experiment with expert agent.
        
        Tests three scenarios:
        1. A_full: Training with expert fully visible
        2. A_solo: Training without expert
        3. A_half: Training with expert visible for 50% of episode
        """
        results = ExperimentResults(
            config=self.config,
            experiment_type=ExperimentType.SOCIAL_LEARNING,
            social_learning_metrics=SocialLearningMetrics()
        )
        
        # Scenario 1: Solo (no expert)
        if self.config.verbose:
            print("Running solo training scenario (A_solo)...")
        solo_scores = []
        for episode_id in range(self.config.num_episodes):
            self.key, subkey = jax.random.split(self.key)
            episode_result = self._simulate_multi_agent_episode(
                subkey, episode_id, scenario="solo"
            )
            solo_scores.append(float(jnp.sum(episode_result.achievements_per_agent)))
            results.episode_results.append(episode_result)
        
        # Scenario 2: Full expert visibility
        if self.config.verbose:
            print("Running full expert visibility scenario (A_full)...")
        full_scores = []
        for episode_id in range(self.config.num_episodes):
            self.key, subkey = jax.random.split(self.key)
            episode_result = self._simulate_multi_agent_episode(
                subkey, episode_id, scenario="full_expert"
            )
            full_scores.append(float(jnp.sum(episode_result.achievements_per_agent)))
            results.episode_results.append(episode_result)
        
        # Scenario 3: Half-visibility (expert removed after 50 timesteps)
        if self.config.verbose:
            print("Running half-visibility scenario (A_half)...")
        half_scores = []
        for episode_id in range(self.config.num_episodes):
            self.key, subkey = jax.random.split(self.key)
            episode_result = self._simulate_multi_agent_episode(
                subkey, episode_id, scenario="half_expert"
            )
            half_scores.append(float(jnp.sum(episode_result.achievements_per_agent)))
            results.episode_results.append(episode_result)
        
        # Expert performance
        if self.config.verbose:
            print("Running expert policy...")
        expert_scores = []
        for episode_id in range(min(10, self.config.num_episodes)):
            self.key, subkey = jax.random.split(self.key)
            episode_result = self._simulate_multi_agent_episode(
                subkey, episode_id, scenario="expert"
            )
            expert_scores.append(float(jnp.sum(episode_result.achievements_per_agent)))
        
        # Calculate cultural transmission score
        ct_score = self.social_learning.calculate_cultural_transmission_score(
            a_full=np.mean(full_scores),
            a_solo=np.mean(solo_scores),
            a_half=np.mean(half_scores),
            expert_performance=np.mean(expert_scores)
        )
        
        results.social_learning_metrics.A_full = np.mean(full_scores)
        results.social_learning_metrics.A_solo = np.mean(solo_scores)
        results.social_learning_metrics.A_half = np.mean(half_scores)
        results.social_learning_metrics.E = np.mean(expert_scores)
        results.social_learning_metrics.cultural_transmission_score = ct_score
        
        if self.config.verbose:
            print(f"\nSocial Learning Results:")
            print(f"  A_solo: {np.mean(solo_scores):.2f} ± {np.std(solo_scores):.2f}")
            print(f"  A_full: {np.mean(full_scores):.2f} ± {np.std(full_scores):.2f}")
            print(f"  A_half: {np.mean(half_scores):.2f} ± {np.std(half_scores):.2f}")
            print(f"  Expert: {np.mean(expert_scores):.2f} ± {np.std(expert_scores):.2f}")
            print(f"  CT Score: {ct_score:.4f}")
        
        return results
    
    def _run_tool_usage_experiment(self) -> ExperimentResults:
        """
        Run multi-agent experiment to measure collaborative tool use.
        
        Expected finding: Agents use other-crafted tools ~90% of the time.
        """
        results = ExperimentResults(
            config=self.config,
            experiment_type=ExperimentType.TOOL_USAGE,
            tool_usage_results=ToolUsageAnalysis()
        )
        
        multi_agent_scores = []
        own_table_uses = {}
        other_table_uses = {}
        
        if self.config.verbose:
            print("Running tool usage measurement experiment...")
        
        for episode_id in range(self.config.num_episodes):
            self.key, subkey = jax.random.split(self.key)
            episode_result = self._simulate_multi_agent_episode(
                subkey, episode_id, scenario="tool_usage"
            )
            
            # Collect scores
            total_achievements = int(jnp.sum(episode_result.achievements_per_agent))
            multi_agent_scores.append(total_achievements)
            
            # Collect tool usage data
            if episode_result.tool_usage_metrics:
                for agent_id, uses in episode_result.tool_usage_metrics.get(
                    "own_crafting_table_uses", {}
                ).items():
                    own_table_uses[agent_id] = own_table_uses.get(agent_id, 0) + uses
                
                for agent_id, uses in episode_result.tool_usage_metrics.get(
                    "other_crafting_table_uses", {}
                ).items():
                    other_table_uses[agent_id] = other_table_uses.get(agent_id, 0) + uses
            
            results.episode_results.append(episode_result)
            
            if self.config.verbose and (episode_id + 1) % self.config.save_interval == 0:
                print(f"Completed {episode_id + 1}/{self.config.num_episodes} episodes")
        
        # Analyze tool usage patterns
        usage_analysis = self.tool_use.analyze_tool_usage_patterns(
            own_table_uses, other_table_uses
        )
        
        results.tool_usage_results.percent_using_others_tables = (
            usage_analysis.get("percent_other_tools", 0.0)
        )
        results.tool_usage_results.multi_agent_mean_achievements = float(
            np.mean(multi_agent_scores)
        )
        
        if self.config.verbose:
            print(f"\nTool Usage Results:")
            print(f"  Own tools: {usage_analysis.get('percent_own_tools', 0.0):.1f}%")
            print(f"  Other tools: {usage_analysis.get('percent_other_tools', 0.0):.1f}%")
            print(f"  Mean multi-agent achievements: {results.tool_usage_results.multi_agent_mean_achievements:.2f}")
            print(f"  Evidence of tool sharing: {usage_analysis.get('evidence_of_tool_sharing', False)}")
        
        return results
    
    def _run_cooperation_competition_experiment(self) -> ExperimentResults:
        """
        Run cooperation vs competition experiments.
        
        Tests four scenarios:
        1. Baseline: Independent rewards
        2. Cooperative: Shared reward
        3. Competitive: Attack bonuses/penalties
        4. Proximity bonus: Rewards for staying near others
        """
        results = ExperimentResults(
            config=self.config,
            experiment_type=ExperimentType.COOPERATION_COMPETITION,
            cooperation_competition_results=CooperationCompetitionMetrics()
        )
        
        scenarios = [
            ("baseline", {"shared_reward": False, "attack_bonus": 0, "attack_penalty": 0}),
            ("cooperative", {"shared_reward": True, "attack_bonus": 0, "attack_penalty": 0}),
            ("competitive", {"shared_reward": False, "attack_bonus": 1.0, "attack_penalty": -0.5}),
            ("proximity_bonus", {"shared_reward": False, "proximity_bonus_weight": 0.1}),
        ]
        
        scenario_scores = {}
        scenario_proximities = {}
        
        for scenario_name, scenario_config in scenarios:
            if self.config.verbose:
                print(f"Running {scenario_name} scenario...")
            
            scores = []
            proximities = []
            
            # Temporarily update config
            old_config = {
                "shared_reward": self.config.shared_reward,
                "attack_bonus": self.config.attack_bonus,
                "attack_penalty": self.config.attack_penalty,
                "proximity_bonus_weight": self.config.proximity_bonus_weight,
            }
            
            self.config.shared_reward = scenario_config.get("shared_reward", False)
            self.config.attack_bonus = scenario_config.get("attack_bonus", 0.0)
            self.config.attack_penalty = scenario_config.get("attack_penalty", 0.0)
            self.config.proximity_bonus_weight = scenario_config.get(
                "proximity_bonus_weight", 0.0
            )
            
            for episode_id in range(self.config.num_episodes):
                self.key, subkey = jax.random.split(self.key)
                episode_result = self._simulate_multi_agent_episode(
                    subkey, episode_id, scenario=scenario_name
                )
                
                scores.append(float(jnp.sum(episode_result.achievements_per_agent)))
                if episode_result.mean_proximity is not None:
                    proximities.append(episode_result.mean_proximity)
                
                results.episode_results.append(episode_result)
            
            scenario_scores[scenario_name] = scores
            scenario_proximities[scenario_name] = proximities
            
            # Restore config
            self.config.shared_reward = old_config["shared_reward"]
            self.config.attack_bonus = old_config["attack_bonus"]
            self.config.attack_penalty = old_config["attack_penalty"]
            self.config.proximity_bonus_weight = old_config["proximity_bonus_weight"]
        
        # Compile results
        results.cooperation_competition_results.baseline_achievements = float(
            np.mean(scenario_scores.get("baseline", [0]))
        )
        results.cooperation_competition_results.cooperative_achievements = float(
            np.mean(scenario_scores.get("cooperative", [0]))
        )
        results.cooperation_competition_results.competitive_achievements = float(
            np.mean(scenario_scores.get("competitive", [0]))
        )
        results.cooperation_competition_results.proximity_bonus_achievements = float(
            np.mean(scenario_scores.get("proximity_bonus", [0]))
        )
        
        if scenario_proximities.get("baseline"):
            results.cooperation_competition_results.baseline_proximity = float(
                np.mean(scenario_proximities["baseline"])
            )
        if scenario_proximities.get("cooperative"):
            results.cooperation_competition_results.cooperative_proximity = float(
                np.mean(scenario_proximities["cooperative"])
            )
        if scenario_proximities.get("competitive"):
            results.cooperation_competition_results.competitive_proximity = float(
                np.mean(scenario_proximities["competitive"])
            )
        if scenario_proximities.get("proximity_bonus"):
            results.cooperation_competition_results.proximity_bonus_proximity = float(
                np.mean(scenario_proximities["proximity_bonus"])
            )
        
        if self.config.verbose:
            self._print_cooperation_results(results.cooperation_competition_results)
        
        return results
    
    def _simulate_multi_agent_episode(
        self,
        key: chex.PRNGKey,
        episode_id: int,
        scenario: str = "baseline"
    ) -> EpisodeResult:
        """
        Simulate a single multi-agent gameplay episode.
        
        Args:
            key: Random key
            episode_id: Episode identifier
            scenario: Experiment scenario name
        
        Returns:
            Episode result with metrics
        """
        # Initialize episode state
        achievements_per_agent = jnp.zeros(self.config.num_agents, dtype=int)
        health_per_agent = jnp.ones(self.config.num_agents) * 9  # Start with full health
        total_reward = 0.0
        reward_per_agent = jnp.zeros(self.config.num_agents)
        proximity_history = []
        
        # Simulate timesteps
        for timestep in range(self.config.max_timesteps):
            key, subkey = jax.random.split(key)
            
            # (In a real implementation, this would call the actual environment)
            # For now, we simulate with random outcomes
            
            # Random achievements (simulated)
            new_achievements = jax.random.bernoulli(subkey, 0.001, (self.config.num_agents,))
            achievements_per_agent = achievements_per_agent + new_achievements.astype(int)
            
            # Health changes (simulated)
            health_delta = jax.random.normal(subkey, (self.config.num_agents,)) * 0.1
            health_per_agent = jnp.clip(health_per_agent + health_delta, 0, 9)
            
            # Calculate rewards
            achievement_reward = jnp.sum(new_achievements).astype(jnp.float32)
            health_reward = jnp.sum(self.config.health_reward_weight * health_delta)
            
            if self.config.shared_reward:
                # In cooperative mode, share reward equally
                step_reward = (achievement_reward + health_reward) / self.config.num_agents
                reward_per_agent = reward_per_agent + jnp.ones(self.config.num_agents) * step_reward
            else:
                # Independent rewards
                reward_per_agent = reward_per_agent + new_achievements.astype(jnp.float32) + (
                    self.config.health_reward_weight * health_delta
                )
            
            total_reward += float(achievement_reward + health_reward)
            
            # Track proximity if needed
            if self.config.track_proximity:
                # Simulated proximity (in real implementation, use actual positions)
                proximity = jax.random.uniform(subkey, ())
                proximity_history.append(float(proximity))
        
        # Compile episode result
        return EpisodeResult(
            episode_id=episode_id,
            scenario=scenario,
            total_achievements=int(jnp.sum(achievements_per_agent)),
            achievements_per_agent=achievements_per_agent,
            avg_health=float(jnp.mean(health_per_agent)),
            final_health=health_per_agent,
            agent_survival=(health_per_agent > 0),
            total_reward=total_reward,
            reward_per_agent=reward_per_agent,
            achievement_reward=float(jnp.sum(new_achievements)),
            health_reward=float(jnp.sum(self.config.health_reward_weight * health_delta)),
            mean_proximity=float(np.mean(proximity_history)) if proximity_history else None,
            agent_proximity_history=proximity_history if proximity_history else None,
        )
    
    def _compute_aggregate_statistics(
        self, results: ExperimentResults
    ) -> ExperimentResults:
        """
        Compute aggregate statistics from episode results.
        
        Args:
            results: Experiment results with episodes
        
        Returns:
            Updated results with aggregate statistics
        """
        achievements = [
            int(r.total_achievements) for r in results.episode_results
        ]
        survival_rates = [
            float(jnp.mean(r.agent_survival)) for r in results.episode_results
        ]
        rewards = [r.total_reward for r in results.episode_results]
        
        results.mean_achievements = float(np.mean(achievements)) if achievements else 0.0
        results.std_achievements = float(np.std(achievements)) if achievements else 0.0
        results.mean_survival_rate = float(np.mean(survival_rates)) if survival_rates else 0.0
        results.mean_episode_reward = float(np.mean(rewards)) if rewards else 0.0
        
        return results
    
    def _print_summary(self, results: ExperimentResults) -> None:
        """Print experiment summary to console."""
        print("\n" + "="*60)
        print(f"EXPERIMENT SUMMARY: {results.experiment_type.value}")
        print("="*60)
        print(f"Episodes: {len(results.episode_results)}")
        print(f"Mean achievements: {results.mean_achievements:.2f} ± {results.std_achievements:.2f}")
        print(f"Mean survival rate: {results.mean_survival_rate:.2%}")
        print(f"Mean episode reward: {results.mean_episode_reward:.2f}")
        print("="*60 + "\n")
    
    def _print_cooperation_results(self, metrics: CooperationCompetitionMetrics) -> None:
        """Print cooperation/competition results."""
        print("\nCooperation vs Competition Results:")
        print(f"  Baseline:        {metrics.baseline_achievements:.2f}")
        print(f"  Cooperative:     {metrics.cooperative_achievements:.2f}")
        print(f"  Competitive:     {metrics.competitive_achievements:.2f}")
        print(f"  Proximity Bonus: {metrics.proximity_bonus_achievements:.2f}")
        print(f"\nProximity Analysis:")
        print(f"  Baseline:        {metrics.baseline_proximity:.2%}")
        print(f"  Cooperative:     {metrics.cooperative_proximity:.2%}")
        print(f"  Competitive:     {metrics.competitive_proximity:.2%}")
        print(f"  Proximity Bonus: {metrics.proximity_bonus_proximity:.2%}")


class ExperimentReporter:
    """Generate reports from experiment results"""
    
    @staticmethod
    def save_results_to_json(
        results: ExperimentResults,
        filepath: str
    ) -> None:
        """
        Save experiment results to JSON file.
        
        Args:
            results: Experiment results to save
            filepath: Output file path
        """
        # Convert results to serializable format
        output = {
            "config": asdict(results.config),
            "experiment_type": results.experiment_type.value,
            "aggregate_statistics": {
                "mean_achievements": results.mean_achievements,
                "std_achievements": results.std_achievements,
                "mean_survival_rate": results.mean_survival_rate,
                "mean_episode_reward": results.mean_episode_reward,
            },
            "timing": {
                "start_time": results.start_time,
                "end_time": results.end_time,
                "duration_seconds": results.duration_seconds,
            },
        }
        
        # Add experiment-specific results
        if results.social_learning_metrics:
            output["social_learning"] = asdict(results.social_learning_metrics)
        if results.tool_usage_results:
            output["tool_usage"] = asdict(results.tool_usage_results)
        if results.cooperation_competition_results:
            output["cooperation_competition"] = asdict(
                results.cooperation_competition_results
            )
        
        with open(filepath, 'w') as f:
            json.dump(output, f, indent=2, default=str)
        
        print(f"Results saved to {filepath}")
    
    @staticmethod
    def generate_summary_report(results: ExperimentResults) -> str:
        """
        Generate a text summary report.
        
        Args:
            results: Experiment results
        
        Returns:
            Summary report as string
        """
        report = f"""
MULTI-AGENT CRAFTAX EXPERIMENT REPORT
{'='*70}

Experiment Type: {results.experiment_type.value.upper()}
Timestamp: {results.start_time}
Duration: {results.duration_seconds:.1f} seconds

Configuration:
  - Number of agents: {results.config.num_agents}
  - Number of episodes: {results.config.num_episodes}
  - Max timesteps per episode: {results.config.max_timesteps}
  - Map size: {results.config.map_size}

Results:
  - Mean achievements per episode: {results.mean_achievements:.2f} ± {results.std_achievements:.2f}
  - Mean survival rate: {results.mean_survival_rate:.2%}
  - Mean episode reward: {results.mean_episode_reward:.2f}

"""
        
        if results.social_learning_metrics:
            report += f"""Social Learning Metrics:
  - A_solo (no expert): {results.social_learning_metrics.A_solo:.2f}
  - A_full (expert visible): {results.social_learning_metrics.A_full:.2f}
  - A_half (expert 50% visible): {results.social_learning_metrics.A_half:.2f}
  - Expert performance: {results.social_learning_metrics.E:.2f}
  - Cultural Transmission Score: {results.social_learning_metrics.cultural_transmission_score:.4f}

"""
        
        if results.tool_usage_results:
            report += f"""Tool Usage Analysis:
  - Multi-agent mean achievements: {results.tool_usage_results.multi_agent_mean_achievements:.2f}
  - Agents using other's tools: {results.tool_usage_results.percent_using_others_tables:.1f}%
  - Evidence of tool sharing: {results.tool_usage_results.percent_using_others_tables > 80}

"""
        
        if results.cooperation_competition_results:
            report += f"""Cooperation vs Competition:
  - Baseline (independent): {results.cooperation_competition_results.baseline_achievements:.2f}
  - Cooperative (shared reward): {results.cooperation_competition_results.cooperative_achievements:.2f}
  - Competitive (attack enabled): {results.cooperation_competition_results.competitive_achievements:.2f}
  - Proximity bonus: {results.cooperation_competition_results.proximity_bonus_achievements:.2f}
  
  Proximity Analysis:
  - Baseline: {results.cooperation_competition_results.baseline_proximity:.2%}
  - Cooperative: {results.cooperation_competition_results.cooperative_proximity:.2%}
  - Competitive: {results.cooperation_competition_results.competitive_proximity:.2%}
  - Proximity bonus: {results.cooperation_competition_results.proximity_bonus_proximity:.2%}

"""
        
        report += "="*70
        return report
