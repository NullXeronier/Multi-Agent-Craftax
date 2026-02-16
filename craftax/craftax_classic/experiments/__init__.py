"""
Multi-Agent Craftax Experiments Package

This package provides comprehensive experimental infrastructure for:
1. Environment Mechanics: Game objectives, constraints, rewards, mob logic
2. Social Capabilities: Social learning, tool use, cooperation/competition
3. Experiment Execution: Running and evaluating experiments
"""

from craftax.craftax_classic.experiments.environment_mechanics import (
    GameObjective,
    PlayerConstraints,
    RewardSystem,
    MobLogic,
    ToolUseMeasurement,
    ToolUsageMetrics,
    ObservationAugmentation,
)

from craftax.craftax_classic.experiments.social_capabilities import (
    SocialLearning,
    EmergentToolUse,
    CooperationAndCompetition,
    SocialLearningMetrics,
    ToolUsageAnalysis,
    CooperationCompetitionMetrics,
)

from craftax.craftax_classic.experiments.experiment_runner import (
    ExperimentRunner,
    ExperimentReporter,
    ExperimentConfig,
    ExperimentType,
    ExperimentResults,
    EpisodeResult,
)

__all__ = [
    # Environment Mechanics
    "GameObjective",
    "PlayerConstraints",
    "RewardSystem",
    "MobLogic",
    "ToolUseMeasurement",
    "ToolUsageMetrics",
    "ObservationAugmentation",
    # Social Capabilities
    "SocialLearning",
    "EmergentToolUse",
    "CooperationAndCompetition",
    "SocialLearningMetrics",
    "ToolUsageAnalysis",
    "CooperationCompetitionMetrics",
    # Experiment Runner
    "ExperimentRunner",
    "ExperimentReporter",
    "ExperimentConfig",
    "ExperimentType",
    "ExperimentResults",
    "EpisodeResult",
]
