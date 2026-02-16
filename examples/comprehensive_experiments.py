"""
Comprehensive examples demonstrating all experimental functionality
for Multi-Agent Craftax environment studies.
"""
import os
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["JAX_TRACEBACK_FILTERING"] = "off"
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.8'  # Adjust memory fraction as needed
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'  # Disable preallocation
os.environ['XLA_PYTHON_CLIENT_ALLOCATOR'] = 'platform'  # Use platform allocator to reduce fragmentation
os.environ['XLA_FLAGS'] = '--xla_gpu_enable_cublaslt=true --xla_gpu_cublas_fallback=true --xla_gpu_enable_command_buffer=""'

import jax
import jax.numpy as jnp
import numpy as np
from pathlib import Path

from craftax.craftax_classic.experiments import (
    # Environment Mechanics
    GameObjective,
    PlayerConstraints,
    RewardSystem,
    MobLogic,
    ToolUseMeasurement,
    ObservationAugmentation,
    # Social Capabilities
    SocialLearning,
    EmergentToolUse,
    CooperationAndCompetition,
    # Experiment Infrastructure
    ExperimentRunner,
    ExperimentReporter,
    ExperimentConfig,
    ExperimentType,
)


def example_1_environment_mechanics():
    """
    Example 1: Demonstrates environment mechanics including:
    - Game objectives (achievement tracking)
    - Player constraints (conflict resolution)
    - Reward system
    - Mob logic for multi-agent scenarios
    """
    print("\n" + "="*70)
    print("EXAMPLE 1: ENVIRONMENT MECHANICS")
    print("="*70)
    
    # Initialize components
    game_objective = GameObjective()
    reward_system = RewardSystem()
    mob_logic = MobLogic()
    tool_measurement = ToolUseMeasurement()
    
    # Example: Achievement Tracking
    print("\n1. GAME OBJECTIVE - Achievement Tracking")
    print("-" * 70)
    num_agents = 4
    num_achievements = 22
    
    # Simulate achievements across episodes
    achievements = jnp.zeros((num_agents, num_achievements), dtype=bool)
    # Some agents complete achievements
    achievements = achievements.at[0, :5].set(True)  # Agent 0 completes 5 achievements
    achievements = achievements.at[1, :3].set(True)  # Agent 1 completes 3 achievements
    
    achieved_counts = game_objective.count_completed_achievements(achievements)
    for agent_id, count in enumerate(achieved_counts):
        print(f"  Agent {agent_id}: {int(count)}/{num_achievements} achievements")
    
    # Example: Reward Calculation
    print("\n2. REWARD SYSTEM - Multi-component Rewards")
    print("-" * 70)
    new_achievements = jnp.array([True, True, False, False], dtype=bool)
    old_achievements = jnp.array([False, False, False, False], dtype=bool)
    
    achievement_reward = reward_system.calculate_achievement_reward(
        jnp.expand_dims(new_achievements, -1).repeat(num_achievements, axis=-1),
        jnp.expand_dims(old_achievements, -1).repeat(num_achievements, axis=-1),
    )
    
    health_delta = jnp.array([0.5, -0.2, 0.1, -0.3])  # Health changes per agent
    health_reward = reward_system.calculate_health_preservation_reward(health_delta)
    
    total_reward = reward_system.calculate_total_reward(
        achievement_reward[:num_agents], health_reward
    )
    
    print(f"  Achievement reward: {achievement_reward}")
    print(f"  Health reward: {health_reward}")
    print(f"  Total reward: {total_reward}")
    
    # Example: Mob Logic (nearest player targeting)
    print("\n3. MOB LOGIC - Nearest Player Targeting")
    print("-" * 70)
    mob_position = jnp.array([32.0, 32.0])  # Mob at (32, 32)
    player_positions = jnp.array([
        [30.0, 30.0],  # Agent 0: distance ~2.8
        [35.0, 35.0],  # Agent 1: distance ~4.2
        [25.0, 25.0],  # Agent 2: distance ~9.9
        [40.0, 40.0],  # Agent 3: distance ~11.3
    ])
    
    target_agent = mob_logic.get_nearest_player(mob_position, player_positions)
    print(f"  Mob position: {mob_position}")
    print(f"  Target agent: {int(target_agent)}")
    distances = jnp.linalg.norm(player_positions - mob_position[None, :], axis=-1)
    for i, d in enumerate(distances):
        print(f"    Agent {i} distance: {float(d):.1f}")
    
    # Example: Tool Usage Tracking
    print("\n4. TOOL USAGE MEASUREMENT - Tracking Block Placements")
    print("-" * 70)
    metrics = tool_measurement.initialize_tool_tracking()
    
    # Simulate tool usage events
    metrics = tool_measurement.record_crafting_table_use(metrics, agent_id=0, table_placer_id=0)
    metrics = tool_measurement.record_crafting_table_use(metrics, agent_id=1, table_placer_id=0)
    metrics = tool_measurement.record_crafting_table_use(metrics, agent_id=2, table_placer_id=0)
    metrics = tool_measurement.record_crafting_table_use(metrics, agent_id=0, table_placer_id=1)
    metrics = tool_measurement.record_crafting_table_use(metrics, agent_id=3, table_placer_id=1)
    
    analysis = tool_measurement.analyze_tool_usage(metrics, num_agents)
    print(f"  Total crafting table uses: {analysis['total_crafting_table_uses']}")
    print(f"  Own table uses: {analysis['total_own_table_uses']}")
    print(f"  Other's table uses: {analysis['total_other_table_uses']}")
    print(f"  Percentage using others' tables: {analysis['percentage_using_others_tables']:.1f}%")
    print(f"  Note: Paper finding shows ~90% use of other agents' tools")


def example_2_social_capabilities():
    """
    Example 2: Demonstrates social capability measurements:
    - Social learning via Cultural Transmission Score
    - Tool use analysis
    - Cooperation vs competition effects
    """
    print("\n" + "="*70)
    print("EXAMPLE 2: SOCIAL CAPABILITIES MEASUREMENT")
    print("="*70)
    
    social_learning = SocialLearning()
    tool_use = EmergentToolUse()
    coop_comp = CooperationAndCompetition()
    
    # Example: Cultural Transmission Score (Social Learning)
    print("\n1. SOCIAL LEARNING - Cultural Transmission Score")
    print("-" * 70)
    print("Formula: CT = 1/2 × (A_full - A_solo)/E + 1/2 × (A_half - A_solo)/E")
    print()
    
    # Simulated scores from paper results
    a_solo = 15.44  # Agent training alone
    a_full = 14.44  # Agent with expert visible
    a_half = 14.68  # Agent with expert visible 50% of episode
    expert_perf = 15.84  # Expert performance
    
    ct_score = social_learning.calculate_cultural_transmission_score(
        a_full, a_solo, a_half, expert_perf
    )
    
    print(f"  A_solo (agent alone): {a_solo:.2f}")
    print(f"  A_full (with expert): {a_full:.2f}")
    print(f"  A_half (expert 50%): {a_half:.2f}")
    print(f"  Expert performance: {expert_perf:.2f}")
    print(f"  Cultural Transmission Score: {ct_score:.4f}")
    print(f"  → Score near 0 means limited social learning (paper finding)")
    
    # Example: Tool Usage Analysis
    print("\n2. TOOL USE ANALYSIS - Emergent Collaboration")
    print("-" * 70)
    
    own_uses = {0: 3, 1: 1, 2: 2, 3: 0}  # Own tool uses per agent
    other_uses = {0: 27, 1: 29, 2: 28, 3: 30}  # Other's tool uses per agent
    
    analysis = tool_use.analyze_tool_usage_patterns(own_uses, other_uses)
    print(f"  Own tools used: {analysis['total_own_tools']} times ({analysis['percent_own_tools']:.1f}%)")
    print(f"  Others' tools used: {analysis['total_tools_used'] - analysis['total_own_tools']} times "
          f"({analysis['percent_other_tools']:.1f}%)")
    print(f"  Collaboration ratio: {analysis['collaboration_ratio']:.1f}:1")
    print(f"  Evidence of tool sharing: {analysis['evidence_of_tool_sharing']}")
    print(f"  → Paper finding: ~90% use other agents' tools")
    
    # Example: Cooperation vs Competition
    print("\n3. COOPERATION vs COMPETITION - Reward Configuration")
    print("-" * 70)
    
    reward_scenarios = coop_comp.setup_reward_scenarios(num_agents=4)
    for scenario_name, config in reward_scenarios.items():
        print(f"\n  {config['name']}:")
        print(f"    Shared reward: {config['shared_reward']}")
        print(f"    Attack bonus: {config.get('attack_bonus', 0)}")
        print(f"    Attack penalty: {config.get('attack_penalty', 0)}")
        print(f"    Proximity bonus: {config.get('proximity_bonus', 0)}")
    
    # Example: Proximity Analysis
    print("\n4. PROXIMITY ANALYSIS - Agent Clustering")
    print("-" * 70)
    
    player_positions = jnp.array([
        [30.0, 30.0],
        [31.0, 31.0],  # Near player 0
        [50.0, 50.0],  # Far from player 0,1
        [51.0, 51.0],  # Near player 2
    ])
    
    proximity = coop_comp.measure_agent_proximity(player_positions, obs_range=5.0)
    print(f"  Player positions: {player_positions}")
    print(f"  Observation range: 5.0")
    print(f"  Fraction of agent pairs within range: {proximity:.2%}")
    print(f"  → Paper finding: Proximity correlates with cooperation outcomes")


def example_3_baseline_experiment():
    """
    Example 3: Run a basic baseline experiment.
    """
    print("\n" + "="*70)
    print("EXAMPLE 3: BASELINE EXPERIMENT")
    print("="*70)
    
    config = ExperimentConfig(
        num_agents=4,
        num_episodes=10,  # Small number for demo
        max_timesteps=1000,
        experiment_type=ExperimentType.BASELINE,
        verbose=True,
    )
    
    print(f"\nRunning {config.num_episodes} episodes with {config.num_agents} agents...")
    print(f"Max timesteps per episode: {config.max_timesteps}\n")
    
    runner = ExperimentRunner(config)
    results = runner.run_experiment()
    
    # Print results
    print(f"\nResults:")
    print(f"  Mean achievements: {results.mean_achievements:.2f} ± {results.std_achievements:.2f}")
    print(f"  Mean survival rate: {results.mean_survival_rate:.2%}")
    print(f"  Mean episode reward: {results.mean_episode_reward:.2f}")
    
    return results


def example_4_social_learning_experiment():
    """
    Example 4: Run social learning experiment.
    """
    print("\n" + "="*70)
    print("EXAMPLE 4: SOCIAL LEARNING EXPERIMENT")
    print("="*70)
    
    config = ExperimentConfig(
        num_agents=4,
        num_episodes=5,  # Small number for demo
        max_timesteps=1000,
        experiment_type=ExperimentType.SOCIAL_LEARNING,
        verbose=True,
    )
    
    print(f"\nThis experiment tests three scenarios:")
    print(f"  1. A_solo: Training without expert")
    print(f"  2. A_full: Training with expert fully visible")
    print(f"  3. A_half: Training with expert visible for 50% of episode\n")
    
    runner = ExperimentRunner(config)
    results = runner.run_experiment()
    
    if results.social_learning_metrics:
        metrics = results.social_learning_metrics
        print(f"\nCultural Transmission Analysis:")
        print(f"  A_solo: {metrics.A_solo:.2f}")
        print(f"  A_full: {metrics.A_full:.2f}")
        print(f"  A_half: {metrics.A_half:.2f}")
        print(f"  Expert: {metrics.E:.2f}")
        print(f"  CT Score: {metrics.cultural_transmission_score:.4f}")
        print(f"  → Near-zero CT indicates limited social learning")
    
    return results


def example_5_cooperation_competition_experiment():
    """
    Example 5: Run cooperation vs competition experiment.
    """
    print("\n" + "="*70)
    print("EXAMPLE 5: COOPERATION vs COMPETITION EXPERIMENT")
    print("="*70)
    
    config = ExperimentConfig(
        num_agents=4,
        num_episodes=5,  # Small number for demo
        max_timesteps=1000,
        experiment_type=ExperimentType.COOPERATION_COMPETITION,
        verbose=True,
    )
    
    print(f"\nTesting four scenarios:")
    print(f"  1. Baseline: Independent rewards")
    print(f"  2. Cooperative: Shared team reward")
    print(f"  3. Competitive: Attack bonuses/penalties")
    print(f"  4. Proximity bonus: Rewards for staying near others\n")
    
    runner = ExperimentRunner(config)
    results = runner.run_experiment()
    
    if results.cooperation_competition_results:
        metrics = results.cooperation_competition_results
        print(f"\nAchievement Comparison:")
        print(f"  Baseline:        {metrics.baseline_achievements:.2f}")
        print(f"  Cooperative:     {metrics.cooperative_achievements:.2f}")
        print(f"  Competitive:     {metrics.competitive_achievements:.2f}")
        print(f"  Proximity Bonus: {metrics.proximity_bonus_achievements:.2f}")
        
        print(f"\nProximity Analysis (fraction of time within view):")
        print(f"  Baseline:        {metrics.baseline_proximity:.2%}")
        print(f"  Cooperative:     {metrics.cooperative_proximity:.2%}")
        print(f"  Competitive:     {metrics.competitive_proximity:.2%}")
        print(f"  Proximity Bonus: {metrics.proximity_bonus_proximity:.2%}")
    
    return results


def example_6_save_results():
    """
    Example 6: Save experiment results to JSON.
    """
    print("\n" + "="*70)
    print("EXAMPLE 6: SAVING RESULTS")
    print("="*70)
    
    config = ExperimentConfig(
        num_agents=4,
        num_episodes=3,
        max_timesteps=500,
        experiment_type=ExperimentType.BASELINE,
        verbose=False,
    )
    
    runner = ExperimentRunner(config)
    results = runner.run_experiment()
    
    reporter = ExperimentReporter()
    
    # Save to JSON
    output_dir = Path("/home/epikskool/workspace/workdir/craft-models/Multi-Agent-Craftax-main/experiments_results")
    output_dir.mkdir(exist_ok=True)
    
    output_file = output_dir / "baseline_experiment_results.json"
    reporter.save_results_to_json(results, str(output_file))
    
    # Generate report
    report = reporter.generate_summary_report(results)
    print(report)
    
    # Save report
    report_file = output_dir / "experiment_report.txt"
    with open(report_file, 'w') as f:
        f.write(report)
    print(f"\nReport saved to: {report_file}")
    
    return results


def example_7_analysis_tools():
    """
    Example 7: Direct use of analysis tools.
    """
    print("\n" + "="*70)
    print("EXAMPLE 7: DIRECT ANALYSIS TOOLS")
    print("="*70)
    
    social_learning = SocialLearning()
    
    # Skill transfer detection
    print("\n1. Detecting Skill Transfer from Expert")
    print("-" * 70)
    
    agent_before = jnp.zeros((4, 22), dtype=bool)
    agent_after = agent_before.at[:, :5].set(True)
    expert_achievements = jnp.zeros(22, dtype=bool).at[:7].set(True)
    
    transfer = social_learning.detect_skill_transfer(
        agent_before, agent_after, expert_achievements
    )
    
    print(f"  New achievements per agent: {float(transfer['num_new_achievements_per_agent']):.1f}")
    print(f"  Transferred achievements per agent: {float(transfer['num_transferred_achievements_per_agent']):.1f}")
    print(f"  Transfer ratio: {transfer['transfer_ratio']:.1%}")
    
    # Expert observability setup
    print("\n2. Expert Visibility Scenarios")
    print("-" * 70)
    
    episode_length = 1000
    timeline = social_learning.setup_expert_visibility_timeline(
        episode_length, expert_visible_until=500
    )
    
    visible_steps = jnp.sum(timeline)
    print(f"  Episode length: {episode_length} steps")
    print(f"  Expert visible until step: 500")
    print(f"  Total visible steps: {int(visible_steps)}")
    print(f"  Visibility fraction: {float(visible_steps)/episode_length:.1%}")


if __name__ == "__main__":
    """
    Run all examples demonstrating Multi-Agent Craftax experiments.
    """
    print("\n")
    print("█" * 70)
    print("█  MULTI-AGENT CRAFTAX EXPERIMENTAL FRAMEWORK")
    print("█  Examples for Environment Mechanics and Social Learning")
    print("█" * 70)
    
    # Run examples
    example_1_environment_mechanics()
    example_2_social_capabilities()
    example_3_baseline_experiment()
    example_4_social_learning_experiment()
    example_5_cooperation_competition_experiment()
    example_6_save_results()
    example_7_analysis_tools()
    
    print("\n" + "█" * 70)
    print("█  ALL EXAMPLES COMPLETED")
    print("█" * 70 + "\n")
