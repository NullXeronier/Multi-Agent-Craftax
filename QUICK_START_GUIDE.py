"""
MULTI-AGENT CRAFTAX EXPERIMENTS - QUICK START GUIDE

Implementation of experimental framework from:
"An Efficient Open World Environment for Multi-Agent Social Learning"
"""

# ==============================================================================
# INSTALLATION
# ==============================================================================

"""
1. Ensure JAX is installed:
   pip install jax jax-numpy flax

2. The experiments package is integrated into Multi-Agent-Craftax:
   - craftax/craftax_classic/experiments/
     ├── environment_mechanics.py
     ├── social_capabilities.py
     ├── experiment_runner.py
     └── __init__.py
"""

# ==============================================================================
# MINIMAL WORKING EXAMPLE
# ==============================================================================

import jax
import jax.numpy as jnp
from craftax.craftax_classic.experiments import (
    ExperimentRunner,
    ExperimentConfig,
    ExperimentType,
    ExperimentReporter,
)

def quick_start():
    """Minimal example: Run a social learning experiment"""
    
    # Configure experiment
    config = ExperimentConfig(
        num_agents=4,
        num_episodes=50,
        max_timesteps=1000,
        experiment_type=ExperimentType.SOCIAL_LEARNING,
        verbose=True,
    )
    
    # Run experiment
    runner = ExperimentRunner(config)
    results = runner.run_experiment()
    
    # Save results
    reporter = ExperimentReporter()
    reporter.save_results_to_json(results, "results.json")
    print(reporter.generate_summary_report(results))
    
    return results

# ==============================================================================
# DETAILED USAGE PATTERNS
# ==============================================================================

# Pattern 1: Using Individual Components
# =======================================

from craftax.craftax_classic.experiments import (
    GameObjective,
    RewardSystem,
    ToolUseMeasurement,
    SocialLearning,
    CooperationAndCompetition,
)

def pattern_1_individual_components():
    """Direct use of individual modules"""
    
    game_objective = GameObjective()
    reward_system = RewardSystem()
    tool_measurement = ToolUseMeasurement()
    
    # Example: Achievement tracking
    achievements = jnp.ones((4, 22), dtype=bool) * 0.5
    counts = game_objective.count_completed_achievements(achievements)
    print(f"Achievements per agent: {counts}")
    
    # Example: Reward calculation
    new_achievements = jnp.zeros((4, 1), dtype=bool)
    old_achievements = jnp.zeros((4, 1), dtype=bool)
    achievement_reward = reward_system.calculate_achievement_reward(
        jnp.concatenate([new_achievements]*22, axis=-1),
        jnp.concatenate([old_achievements]*22, axis=-1)
    )
    print(f"Achievement rewards: {achievement_reward}")
    
    # Example: Tool tracking
    metrics = tool_measurement.initialize_tool_tracking()
    metrics = tool_measurement.record_crafting_table_use(metrics, 0, 0)
    metrics = tool_measurement.record_crafting_table_use(metrics, 1, 0)
    analysis = tool_measurement.analyze_tool_usage(metrics, 4)
    print(f"Tool usage analysis: {analysis}")


# Pattern 2: Custom Experiment Runner
# ====================================

def pattern_2_custom_experiment():
    """Create and run custom experiment scenario"""
    
    config = ExperimentConfig(
        num_agents=4,
        num_episodes=20,
        experiment_type=ExperimentType.COOPERATION_COMPETITION,
        # Customize rewards
        achievement_reward=1.0,
        health_reward_weight=0.1,
        proximity_bonus_weight=0.05,
        track_tool_usage=True,
        track_proximity=True,
        verbose=True,
    )
    
    runner = ExperimentRunner(config)
    results = runner.run_experiment()
    
    # Access results
    print(f"Mean achievements: {results.mean_achievements:.2f}")
    print(f"Mean survival: {results.mean_survival_rate:.2%}")
    
    if results.cooperation_competition_results:
        print(f"Cooperation performance: {results.cooperation_competition_results.cooperative_achievements:.2f}")
        print(f"Competition performance: {results.cooperation_competition_results.competitive_achievements:.2f}")
    
    return results


# Pattern 3: Social Learning Analysis
# ===================================

def pattern_3_social_learning_analysis():
    """Direct analysis of social learning scenarios"""
    
    from craftax.craftax_classic.experiments import SocialLearning
    
    social_learning = SocialLearning()
    
    # Simulated scores from training
    a_solo = 15.44
    a_full = 14.44
    a_half = 14.68
    expert_perf = 15.84
    
    # Calculate Cultural Transmission Score
    ct_score = social_learning.calculate_cultural_transmission_score(
        a_full=a_full,
        a_solo=a_solo,
        a_half=a_half,
        expert_performance=expert_perf
    )
    
    print(f"Cultural Transmission Score: {ct_score:.4f}")
    print(f"Interpretation: Score near 0 means limited social learning")
    
    # Measure learning benefit
    scores_with_expert = jnp.array([14.2, 14.8, 14.1, 15.0])
    scores_without_expert = jnp.array([15.2, 15.8, 15.1, 16.0])
    expert_scores = jnp.array([15.8, 16.2, 16.0, 15.5])
    
    benefit = social_learning.measure_learning_benefit(
        scores_with_expert,
        scores_without_expert,
        expert_scores
    )
    
    print(f"Learning benefit analysis: {benefit}")


# Pattern 4: Tool Use Analysis
# ============================

def pattern_4_tool_use_analysis():
    """Analyze emergent tool sharing"""
    
    from craftax.craftax_classic.experiments import EmergentToolUse
    
    tool_use = EmergentToolUse()
    
    # Simulated tool usage data
    own_uses = {0: 5, 1: 3, 2: 4, 3: 2}
    other_uses = {0: 45, 1: 47, 2: 46, 3: 48}
    
    analysis = tool_use.analyze_tool_usage_patterns(own_uses, other_uses)
    
    print(f"Own tool usage: {analysis['percent_own_tools']:.1f}%")
    print(f"Other's tool usage: {analysis['percent_other_tools']:.1f}%")
    print(f"Tool sharing detected: {analysis['evidence_of_tool_sharing']}")
    print(f"Expected from paper: ~90% use other's tools")


# Pattern 5: Proximity and Cooperation
# =====================================

def pattern_5_proximity_analysis():
    """Analyze proximity effects on cooperation"""
    
    from craftax.craftax_classic.experiments import CooperationAndCompetition
    
    coop_comp = CooperationAndCompetition()
    
    # Simulate agent positions
    player_positions = jnp.array([
        [30.0, 30.0],
        [31.0, 31.0],  # Close to agent 0
        [50.0, 50.0],  # Far from others
        [51.0, 51.0],  # Close to agent 2
    ])
    
    # Measure proximity
    proximity = coop_comp.measure_agent_proximity(player_positions, obs_range=5.0)
    print(f"Fraction of pairs within observation range: {proximity:.2%}")
    
    # Calculate proximity bonus
    bonus = coop_comp.calculate_proximity_bonus(
        player_positions,
        obs_range=7.0,
        bonus_weight=0.1
    )
    print(f"Proximity bonuses: {bonus}")


# ==============================================================================
# EXPERIMENT TYPES SUMMARY
# ==============================================================================

"""
1. BASELINE EXPERIMENT (ExperimentType.BASELINE)
   Purpose: Establish baseline multi-agent performance
   Config:
       experiment_type=ExperimentType.BASELINE
   Metrics:
       - mean_achievements
       - survival_rate
       - episode_reward

2. SOCIAL LEARNING EXPERIMENT (ExperimentType.SOCIAL_LEARNING)
   Purpose: Measure agents' ability to learn from experts
   Runs 3 scenarios:
       - A_solo: Training without expert
       - A_full: Training with expert fully visible
       - A_half: Training with expert visible 50% of time
   Output:
       - Cultural Transmission Score (CT)
       - Paper finding: CT ≈ -0.056 (limited learning)

3. TOOL USAGE EXPERIMENT (ExperimentType.TOOL_USAGE)
   Purpose: Measure collaborative tool sharing
   Config:
       track_tool_usage=True
   Metrics:
       - Percent using own tools (~10%)
       - Percent using other's tools (~90%)
       - Tool sharing evidence

4. COOPERATION_COMPETITION EXPERIMENT (ExperimentType.COOPERATION_COMPETITION)
   Purpose: Test effects of cooperation vs competitive incentives
   Runs 4 scenarios:
       - Baseline: Independent rewards
       - Cooperative: Shared team reward
       - Competitive: Attack bonuses/penalties
       - Proximity_bonus: Proximity-based rewards
   Metrics:
       - Achievement comparison
       - Proximity analysis (fraction of pairs within view)
"""

# ==============================================================================
# DATA STRUCTURES
# ==============================================================================

"""
ExperimentConfig
  - num_agents: int (default 4)
  - num_episodes: int
  - max_timesteps: int (default 10000)
  - experiment_type: ExperimentType
  - achievement_reward: float (default 1.0)
  - health_reward_weight: float (default 0.1)
  - shared_reward: bool (for cooperative mode)
  - attack_bonus: float (for competitive mode)
  - attack_penalty: float (for competitive mode)
  - proximity_bonus_weight: float (for proximity bonus mode)
  - track_tool_usage: bool
  - track_proximity: bool
  - verbose: bool

ExperimentResults
  - config: ExperimentConfig
  - episode_results: List[EpisodeResult]
  - mean_achievements: float
  - std_achievements: float
  - mean_survival_rate: float
  - mean_episode_reward: float
  - social_learning_metrics: Optional[SocialLearningMetrics]
  - tool_usage_results: Optional[ToolUsageAnalysis]
  - cooperation_competition_results: Optional[CooperationCompetitionMetrics]
  - duration_seconds: float
"""

# ==============================================================================
# FILE STRUCTURE
# ==============================================================================

"""
Multi-Agent-Craftax-main/
├── craftax/craftax_classic/
│   ├── experiments/
│   │   ├── __init__.py                      (Package initialization)
│   │   ├── environment_mechanics.py          (Core environment logic)
│   │   ├── social_capabilities.py            (Social learning measurement)
│   │   └── experiment_runner.py              (Experiment orchestration)
│   ├── envs/
│   │   └── craftax_symbolic_env.py          (Main environment)
│   ├── constants.py
│   └── ...other files...
│
├── examples/
│   └── comprehensive_experiments.py          (Complete usage examples)
│
├── EXPERIMENTAL_IMPLEMENTATION_GUIDE.py      (Detailed guide)
├── QUICK_START_GUIDE.py                      (This file)
└── README.md                                 (Original project README)
"""

# ==============================================================================
# KEY FINDINGS FROM PAPER
# ==============================================================================

"""
1. Social Learning Limited
   - Expert present doesn't significantly improve learning
   - CT Score ≈ 0 (actually slightly negative)
   - Reason: Agents don't maintain proximity to learn from experts

2. Tool Sharing Drives Multi-Agent Performance
   - ~90% of crafting table uses are from other agents' tables
   - Implicit cooperation through environment modification
   - Agents benefit not from imitation but from shared resources

3. Cooperation vs Competition
   - Competition reduces proximity (agents spread out)
   - Cooperation increases proximity but increases noisy signal
   - Neither improves performance without effective skill transfer

4. Key Insight
   - Current RL methods (PPO, IPPO) not sufficient for social learning
   - Need algorithms that enable rapid skill acquisition
   - Problem: With current methods, staying near experts costs more than benefits
"""

# ==============================================================================
# COMMON CUSTOMIZATIONS
# ==============================================================================

"""
Changing Reward Weights:
    config = ExperimentConfig(
        achievement_reward=2.0,          # Double achievement bonus
        health_reward_weight=0.2,        # Increase health importance
        proximity_bonus_weight=0.5       # Strong proximity incentive
    )

Custom Reward Scenario:
    config = ExperimentConfig(
        shared_reward=True,              # All agents share rewards
        attack_bonus=2.0,                # Stronger attack incentive
        attack_penalty=-1.0              # Harsher attack penalty
    )

Data Collection:
    config = ExperimentConfig(
        track_tool_usage=True,           # Record tool usage patterns
        track_proximity=True,            # Record proximity timeseries
        save_interval=10,                # Print progress every 10 episodes
        verbose=True                     # Detailed output
    )

Episode-Level Customization:
    config = ExperimentConfig(
        num_episodes=1000,               # More episodes for better statistics
        max_timesteps=5000,              # Shorter episodes
        num_agents=8                     # More agents
    )
"""

# ==============================================================================
# TROUBLESHOOTING
# ==============================================================================

"""
Issue: JAX import errors
Solution: pip install --upgrade jax jax-numpy

Issue: Module not found errors
Solution: Make sure you're in the Multi-Agent-Craftax-main directory
         and have installed craftax package

Issue: Slow execution
Solution: Run on GPU with JAX CUDA support
         Reduce num_episodes for testing
         Use fewer agents

Issue: Results don't match paper
Solution: This is simulated environment (not actual JAX-compiled env)
         Real implementation requires actual environment stepping
         Results demonstrate framework structure, not numerical accuracy
"""

# ==============================================================================
# NEXT STEPS
# ==============================================================================

"""
1. Read EXPERIMENTAL_IMPLEMENTATION_GUIDE.py for detailed docs
2. Run examples/comprehensive_experiments.py to see all features
3. Understand the paper findings (attached PDF)
4. Integrate with actual Craftax environment stepping
5. Extend with custom analysis and metrics
6. Design new experiments based on paper insights
"""

if __name__ == "__main__":
    print("""
    Multi-Agent Craftax Experiments Framework
    
    Quick Start Options:
    1. Run: python -c "from examples.comprehensive_experiments import example_1_environment_mechanics; example_1_environment_mechanics()"
    2. Run all examples: python examples/comprehensive_experiments.py
    3. Run baseline: python -c "from quick_start_guide import quick_start; quick_start()"
    4. Read: EXPERIMENTAL_IMPLEMENTATION_GUIDE.py
    
    Import Examples:
    from craftax.craftax_classic.experiments import (
        ExperimentRunner, ExperimentConfig, ExperimentType
    )
    """)
