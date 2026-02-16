# AN EFFICIENT OPEN WORLD ENVIRONMENT FOR MULTI-AGENT SOCIAL LEARNING

**A PREPRINT**

**Authors:** Eric Ye¹, Ren Tao¹, Natasha Jaques¹  
¹Paul G. Allen School of Computer Science and Engineering, University of Washington  
{ericy4, taocla17, nj}@cs.washington.edu

**Date:** August 22, 2025

---

## ABSTRACT

Many challenges remain before AI agents can be deployed in real-world environments. However, one virtue of such environments is that they are inherently multi-agent and contain human experts. Using advanced social intelligence in such an environment can help an AI agent learn adaptive skills and behaviors that a known expert exhibits. While social intelligence could accelerate training, it is currently difficult to study due to the lack of open-ended multi-agent environments. 

In this work, we present an environment in which multiple self-interested agents can pursue complex and independent goals, reflective of real world challenges. This environment will enable research into the development of socially intelligent AI agents in open-ended multi-agent settings, where agents may be implicitly incentivized to cooperate to defeat common enemies, build and share tools, and achieve long horizon goals. 

In this work, we investigate the impact on agent performance due to social learning in the presence of experts and implicit cooperation such as emergent collaborative tool use, and whether agents can benefit from either cooperation or competition in this environment.

---

## 1. Introduction

The real world is inherently multi-agent. For AI systems ranging from autonomous cars to household and digital assistants to be useful to people, they require social intelligence to effectively navigate human multi-agent environments. Despite additional challenges like coordinating with other agents, multi-agent systems also present new opportunities. As intelligent (human) agents complete their independent tasks in the real world, they demonstrate highly effective behaviors honed by a lifetime of experience (Rendell et al., 2010). If AI agents could effectively leverage this information, they could not only learn to rapidly acquire complex skills, but also adapt online to environmental changes, addressing fundamental challenges in AI relating to learning and generalization.

In this paper, we introduce **Multi-Agent Craftax (MAC)**, an open-ended MARL environment designed to test the social intelligence of AI agents in a highly performant manner. Our environment is capable of investigating questions related to:
- Social learning
- Collaborative tool use
- The emergence of complex skills
- How these factors are affected by incentives to cooperate or compete

Built on the high-performance, JAX-based Craftax environment (Matthews et al., 2024), MAC is capable of running **100 million training steps in less than one hour on a single GPU**. 

In this dynamic environment, multiple agents can pursue independent goals, which each require complex, long-horizon planning in a large, partially-observable, sparse reward environment. Importantly, the goals share underlying subtasks, such as tool crafting, so agents with social learning and cooperation skills can more effectively achieve their goals. Thus, MAC is designed to facilitate research into methods that improve agents' abilities to learn, interact, and adapt in the presence of other intelligent agents.

### Key Contributions

**Social Learning** — Learning how to learn from other agents — could improve generalization of AI agents by enabling them to rapidly acquire new skills from experts present in their environment (Ndousse et al., 2021; Filos et al., 2021; Bhoopchand et al., 2023). Consider an office robot tasked with processing trash. Initially unaware of the trash categorizations and bin locations, it can rapidly learn these by observing where workers throw trash into which bins. Exploration is costly, creating conditions where social learning is especially beneficial (Laland, 2004).

**Emergent Collaborative Tool Use** — Tool use is a core component of human social learning and our cultural and technological evolution (Van Schaik and Pradhan, 2003; Humphrey, 1976; Boyd et al., 2011). A person creating and leaving a tool in a shared environment facilitates social learning by structuring the environment so others can more easily discover how to use and manufacture tools (Henrich and Tennie, 2017). MAC uniquely presents an opportunity to study how agents share tools in an environment where one agent's progress fundamentally alters the environment to benefit others.

**Cooperation vs. Competition in Mixed-Motive Settings** — We study how competitive and cooperative pressures within MAC affect social learning, tool sharing, and agent performance. The environment has mixed-motive incentives, where agents can benefit both from cooperating (by sharing tools or teaming up against common enemies) and competing (by consuming resources or attacking others).

### Key Findings

While we find interesting evidence of **shared tool use** (agents use tools crafted by other agents 90% of the time), we find little indication that existing methods are effective at using social learning to improve performance on the demanding, long horizon tasks in MAC. This suggests further research into improving the ability of state-of-the-art MARL algorithms to rapidly acquire skills from others using social learning is needed.

---

## 2. Related Works

### Multi-Agent Environments
Many MARL environments (e.g. MADDPG (Lowe et al., 2017), Starcraft Multi-Agent Challenge (SMAC) (Samvelyan et al., 2019), and Melting Pot (Leibo et al., 2021)) focus on agent cooperation or coordination, but few share our focus on learning from independent agents with long-horizon, hard-exploration tasks. While Neural MMO is a massively-multiplayer open-ended environment, Suarez et al. (2019) mainly investigate how competition drives the emergence of intelligent behavior. We test both competition and cooperation, but primarily focus on studying and improving the ability of agents to learn socially from others and implicitly cooperate.

### Minecraft Research
Many environments based on Minecraft (Mojang Studios, 2009; Guss et al., 2019; Mao et al., 2021), such as Minecraft Building Assistance Game (Laidlaw et al., 2024) and VillagerBench (Dong et al., 2024), have been created because of its long horizon, sparse rewards, and potential for emergence of complex behavior. One such case is Crafter (Hafner, 2021), which is designed to be challenging, with achievements representing significant milestones in performance. However, because it can only be simulated on a CPU due to being written in pure Python, the benchmark is limited to only 1 million environment interactions.

### JAX-based Environments
JAX (Bradbury et al., 2018) is a Python library that compiles and optimizes array computation and automatic differentiation to run on hardware accelerators such as GPUs and TPUs, enabling speedup of many magnitudes (Rutherford et al., 2024). Several multi-agent environments based on JAX have been proposed recently (e.g. Ruhdorfer et al. (2024); Jha et al.; Hou et al. (2024)), but they again focus on cooperation. 

Of greater interest is **Craftax** (Matthews et al., 2024), a single-agent JAX implementation of Crafter. It offers significant computational speed improvements, running up to **250 times faster** than the Python-native Crafter, while retaining the core gameplay. Even in the single-agent setting, current RL methods like global and episodic exploration struggle to make significant progress on this benchmark, demonstrating its value for driving AI research (Matthews et al., 2024). 

In this work, we build on Craftax by adapting it for the multi-agent setting. We believe that our **MAC environment is the first multi-agent Minecraft-like environment entirely written in JAX**.

### Multi-Agent Social Learning
It is well-known that acquiring skills by learning from expert agents via imitation learning can massively improve sample complexity vs. random exploration, especially in sparse reward problems (see e.g. Nair et al. (2018)). Recently, there have been efforts to train RL agents to use social learning to learn to learn from experts to acquire information that can enable online adaptation to novel environments (Ndousse et al., 2021; Filos et al., 2021). 

Additionally, Bhoopchand et al. (2023) proposed a metric to quantify the degree of social learning, which we adapt in this work. A 2010 study by Rendell et al. (2010) found that copying strategies improved performance in a multi-agent multi-armed bandit tournament. They found that the more agents copied, the better they did in the tournament, with the most successful strategies performing copy on over 90% of turns (Rendell et al., 2010). Copying was so effective since each agent was attempting to win and play the most rewarding strategy. Thus, we designed MAC to represent a realistic multi-agent environment in which other self-interested, intelligent agents independently pursue their own goals.

---

## 3. Background

### Partially Observable Markov Games
The environment is modeled as a partially observable Markov game:

**M = (S, A, T, R, Ω, O, γ)**

Where:
- **S, A, and Ω** define the environment's joint state, action, and observation space respectively (Grupen et al., 2022)
- In each environment interaction, agent *i* selects action **a_i ∈ A_i**, yielding the joint action **(a₁, ..., aₙ)** for all agents
- The environment subsequently transitions to a new state using **T : S × A → S**
- Produces the corresponding observations consistent with **O : S × A → Ω**
- The reward is calculated according to **R : S × A → Rⁿ**

The goal of each agent's policy **π_i : Ω_i → A_i** is to maximize its own expected future discounted reward:

**E[∑_{t=0}^∞ γᵗ r_t^i]**

where **γ ∈ [0,1]** is the discount factor and **r_t^i** is the reward at time *t* for agent *i*. The set of all agents' policies **π = (π₁, ..., πₙ)** is referred to as the joint policy.

---

## 4. Environment Mechanics

In this work, we extend the Craftax-Classic environment to make it multi-agent. This section describes the game mechanics of the environment.

### Game Objective
The core game is equivalent to Craftax-Classic (Matthews et al., 2024), a performance-optimized version of Crafter (Hafner, 2021). Agents complete as many achievements as possible in a single episode while surviving with positive health by:
- Keeping their intrinsics (food, water, energy) positive
- Avoiding attacks from zombies and skeletons (mobs)

Some achievements, such as making a Furnace, require prerequisite tasks such as collecting stones. Other achievements, such as EAT COW, can be completed without prerequisites.

### Technology Tree
The environment features **22 Achievements** structured in a technology tree (see Figure 2 in original paper) that balances depth and breadth. Achievements are the main comparison method of the performance of different training methodologies.

**Achievement List:**
1. WakeUp
2. CollectWood
3. PlaceTable
4. CollectSapling
5. CollectDrink
6. MakeWoodSword
7. MakeWoodPickaxe
8. PlacePlant
9. EatPlant
10. EatCow
11. CollectStone
12. PlaceStone
13. DefeatZombie
14. DefeatSkeleton
15. MakeStonePickaxe
16. MakeStoneSword
17. PlaceFurnace
18. CollectCoal
19. CollectIron
20. MakeIronPickaxe
21. MakeIronSword
22. CollectDiamond

### Observations and Actions
The observation and action space is the same as Craftax-Classic, except at each timestep, the environment provides additional information about other players to each player in the observation space, and operates with one observation and action per player.

### Rewards
Rewards are calculated for each agent individually and returned as an array with the same length as the number of agents:
- **+1** if an achievement was achieved during an environment step
- **+0.1 × Δhealth** to encourage agents to preserve their health

### Player Constraints
In MAC, no two agents can place a block or perform a DO on the same space. If two or more players attempt to do so during same time step, one random player will complete the action, while the other players' actions are ignored. This prevents players from exploiting the game to acquire duplicate resources from the same block, and more closely models real-world dynamics.

### Mob Logic
We update the mob logic to only consider the nearest player when determining the mob's next move, using distance from this player to determine whether to spawn or despawn.

### Measuring Tool Use
We modified the environment to track which agent placed a block, and then tracked how often each agent used its own crafting table versus one placed by another agent.

---

## 5. Quantifying Social Capabilities

In our experimental setup, we investigate three facets of social intelligence:
1. **Social learning**
2. **The emergence of collaborative tool use**
3. **Cooperation and competition**

We designed experiments to explore each of the following facets.

### 5.1 Social Learning

Agents which are effective social learners should be able to learn more effectively when there is an expert present in their environment demonstrating highly rewarding behavior. Therefore, we pre-train an expert policy in the environment, and investigate a setting where we have an agent training with other pre-trained experts, updating only the agent every rollout. 

Since we want to measure social learning, all agents should benefit equally from tools placed by the expert. The experts are placed normally in the environment for all instances, able to perform the same actions as the player, but are made invisible to the player's observations when they are "removed".

#### Cultural Transmission Score
In order to quantify whether agents are able to acquire knowledge from experts via social learning, and maintain that improvement once the demonstrator has departed, we measure the **cultural transmission score** first introduced in Bhoopchand et al. (2023):

**CT := 1/2 × (A_full - A_solo)/E + 1/2 × (A_half - A_solo)/E**

Where:
- **A_full** = agent's score trained with the expert
- **A_solo** = agent's score trained without observing the expert
- **A_half** = agent trained initially with the expert, but with the expert removed from its observations after 50 time steps in every episode
- **E** = performance of the expert

We use this measure to quantify the degree of social learning of different methods in MAC.

### 5.2 Emergent Collaborative Tool Use

We begin by comparing the average performance of agents in the multi-agent environment with the performance of their single agent counterpart. Unlike in the previous setting, all agents are learning from scratch and there are no experts. Thus, improvements in performance due to having multiple agents vs. a single-agent could be due to:
- The emergence of cooperation
- Social learning
- Shared use of tools

To test this, we modified the environment to track which player placed down each crafting table and furnace and compared how often an agent used its own tools versus another agent's. Should agents that use others' resources perform better, this could present collaborative behavior as an area of further research.

### 5.3 Cooperation and Competition

We investigate the behavior of agents in the open-world environment to observe if they exhibit cooperative behavior, or if they deem it better to perform actions independently:

**To incentivize cooperation:**
- Train agents on a shared collective reward

**To incentivize competition:**
- Introduce a **+1** reward for attacking other agents
- Introduce a **-0.5** reward for being attacked

We also track the agents' **proximity** by measuring the fraction of time players are within view of each other. We experiment with rewarding agents for maintaining higher proximity to assess impact on performance:
- A correlation between higher proximity and higher scores would imply the environment implicitly incentivizes cooperation (through sharing tools or group protection from mobs)
- A correlation between greater distance and higher scores could imply that competing for resources poses a significant challenge

### Implementation of Baseline Methods

We used **Independent PPO (IPPO)** (De Witt et al., 2020; Yu et al., 2022), a state-of-the-art MARL algorithm which trains all agents independently with PPO with no additional information sharing mechanisms. We evaluated all of the agents simultaneously each step, and independently applied PPO updates after each environment batch. 

The PPO algorithm is based on:
- CleanRL (Huang et al., 2022)
- Recurrent PPO in JAX (Pramanik, 2023)
- PureJaxRL (Lu et al., 2022)

For the social learning algorithm, we chose to use a version where an auxiliary loss is added to the loss for each agent's loss (Ndousse et al., 2021). 

**All experiments were run with:**
- 4 agents
- 100 million steps
- Nvidia L40 GPU
- Hundreds of environments in parallel

---

## 6. Experimental Results

### 6.1 Social Learning

#### Experimental Setup
We initially trained experts using IPPO. Subsequently, we placed those experts in the same environment as a new agent, and at each step, we only updated the new agent. We repeated this experiment but removed the observations of the experts halfway after 50 steps into the environment. Furthermore, we tested a scenario where the agent could not observe the expert at all as a control.

#### Results

| Scenario | Mean Achievements |
|----------|------------------|
| Solo | 15.44 ± 1.28 |
| w/ Expert | 14.44 ± 1.37 |
| w/ Expert (aux) | 15.44 ± 1.35 |
| w/ Expert half | 14.68 ± 1.31 |
| w/ Expert half (aux) | 15.12 ± 1.29 |
| Expert Score | 15.84 ± 1.78 |

**Key Finding:** There was no discernible improvement in observing the expert, and we achieved almost identical average achievements per episode.

Given that the expert used to train the agents achieved **15.84 ± 1.78** per episode, this yields:
- **Cultural transmission without auxiliary loss:** -0.056 ± 0.083
- **Cultural transmission with auxiliary loss:** -0.010 ± 0.080

Since factoring in error the cultural transmission hovers around 0, this suggests that **the presence of experts in our current setup does not help agents learn faster**. We investigate this in later sections by verifying whether agents are within view to each other, which is vital for copying.

### 6.2 Emergent Collaborative Tool Sharing

#### Performance Comparison
The first part of this investigation consists of comparing single and multi-agent performance on the achievements in the game. We notice that:
- The single agent version and the multi-agent version have similar scores
- In the multi-agent environment, agents had higher average probability of reaching the more difficult achievements, such as placing furnaces and collecting coal
- Training with an expert that can be observed or training from scratch did not offer any improvements compared to training multiple independent agents

#### Tool Usage Analysis
Thus, a better multi-agent performance does not necessarily imply that agents benefit from social learning, even if other agents develop skills that could be useful to learn from. Instead, higher multi-agent performance can be attributed to **agents sharing tools**.

Since agents can use other agents' tools, they may be able to skip unnecessary prerequisites. For example:
- If an agent lacking the materials for a crafting table finds one placed by another agent, it can more quickly reach other achievements
- Repeating an achievement does not provide further reward, so it can be more beneficial to find an existing crafting table rather than crafting another

**Key Finding:** When using a table, agents had a **less than 10% chance of using their own table**, which is less than the probability of randomly picking an agent's table with equal chance. This possibly suggests that agents tend to (perhaps unintentionally) favor other agents' tools. 

Thus, even if the agents are self-interested, they unknowingly assist each other simply by modifying the shared environment. **Agents use tools crafted by other agents 90% of the time**, highlighting implicit cooperation in the shared environment.

### 6.3 Cooperation versus Competition

#### Experimental Setup
We experiment with:
1. **Increasing competitive pressures** (enabling agents to attack each other)
2. **Increasing cooperative incentives** (training on a shared reward)

#### Results
As shown in the results, the total achievements attained in both settings decreased from the baseline IPPO with independent rewards scenario:
- The shared cooperative reward was harder to optimize because it provided a noisier signal about which of each agent's actions led to higher rewards (Foerster et al., 2018)
- In the competitive setting, achievements also decreased, suggesting that in this environment, increased competition led to lower performance, rather than driving the emergence of more complex behavior, as suggested by Suarez et al. (2019)

#### Proximity Analysis
One possible explanation relates to the proximity agents maintain from each other:
- **Cooperative setting:** Agents maintain greater proximity
- **Competitive setting:** Agents maintain less proximity
- The fact that greater competition drove agents further apart, and also resulted in lower achievements, suggests an interesting interpretation

We know from studies of human social learning (e.g. Henrich et al., 2015) that for people to observe and learn from one another, they must maintain close proximity. Therefore, we hypothesized that a **lack of proximity** between the agents in MAC could explain why techniques that have previously proven useful for enabling social learning in other environments (such as the social auxiliary loss proposed by Ndousse et al. (2021)) did not lead to higher performance, even in the presence of experts.

Without any explicit reward, agents do not stay close to each other in MAC, which provides support for this hypothesis.

#### Proximity Bonus Experiment
To counteract this, we tried adding a proximity bonus to the reward in order to incentivize players to stay close to each other:
- Increasing the proximity bonus increased the proximity (as expected)
- But it decreased the rewards from the environment
- The additional proximity bonus allowed players to learn to follow each other, but this resulted in lower total rewards and achievements

#### Interpretation
The lack of proximity as the training went on can explain why adding a social auxiliary loss did not improve compared to IPPO, since it is based on predicting information about agents within each agent's field of view. 

We hypothesize that **because current social learning techniques do not yet enable rapidly acquiring skills from other observable agents, staying near other agents does not pay off in terms of skill discovery, but proves costly because it reduces exploration and resource collection**.

---

## 7. Discussion and Conclusion

We propose the first multi-agent adaptation of Craftax, presenting significant exploration, long-term planning, and reasoning challenges. MAC enables rapid iteration and improvement of the social intelligence of AI agents.

### Summary of Findings

We conduct initial tests of state-of-the-art MARL algorithms with respect to three capabilities:

1. **Social Learning:** We find that agents learning in a multi-agent world in the presence of a pre-trained expert do not perform significantly better than agents training alone, indicating they have little ability to acquire skills from other intelligent agents via social learning.

2. **Tool Sharing:** However, the multi-agent environment does provide some boost to acquiring more complex skills because other agents modify the environment, enabling agents to share crafted tools.

3. **Cooperation and Competition:** We test the effects of both cooperation and competition in the environment, finding that these incentives can shape the proximity agents maintain to each other and in turn their performance.

### Implications

Our results suggest that **significant research in developing better social learning algorithms is needed**. We hope that this benchmark will accelerate this research and bring us a step closer toward socially intelligent agents that can rapidly acquire skills and generalize to new environments by learning from others.

### Future Work

While it is challenging for agents to perform well in this environment in a small number of interactions, Matthews et al. (2024) produced a model that consistently completed around 90% of achievements after training for a billion interactions in the Craftax-Classic environment, but lacked good sample efficiency. 

However, we believe that **if agents could build on skills acquired from other agents via social learning, sample complexity could be significantly reduced**.

---

## Appendices

### A. Agent Observations

The environment offers both **Symbolic** and **Pixel** environments:
- **Pixel environment:** Directly shows the game in terms of RGB pixels
- **Symbolic environment:** Expresses the game state in a more compact way that is easier to process for machines

Most experiments used the Symbolic environment as it requires:
- A smaller neural network
- Less training
- Faster iteration

#### A.1 Symbolic Environment Observations

The following are the observations in the Symbolic Environment:

1. **21 × 7×9 grids** (one-hot encoded) showing surrounding objects or mobs around the player, who is always in the center of the grid
   - Each grid indicates different objects or mobs
   - 1 = specific mob or object present
   - 0 = no mob or object of that type at that location
   - Observed mobs include: zombies, skeletons, cows, arrows, and other players

2. **Inventory entries** for each player item
   - 0.0 = player does not have a specific item
   - 0.9 = player has 9 items of that type

3. **Intrinsic entries** (health, food, drink, energy)
   - 0.0 = player does not have any of that intrinsic
   - 0.9 = player has the max of that intrinsic

4. **One-hot encoding** for each of the 4 possible player directions

5. **Light level** of the environment

6. **Boolean flags:**
   - Whether the player is sleeping
   - Whether the player is alive

#### Multi-Agent Observations
We also offer a setting for players to observe each other, in which case the following items are also visible for each player if the player is within view:
- One-hot 7×9 map, with a 1 in the position of the player
- Inventories of the player
- Intrinsics of the player (health, food, drink, and energy)
- One-hot encoding of the player's direction

### B. Agent Actions

This environment implements a **discrete action space**, which can be used with many modern deep RL algorithms. At each time step, each player picks one of **17 actions**:

**Movement Actions:**
- LEFT
- RIGHT
- UP
- DOWN

**Interaction:**
- DO action for interacting with objects
- Crafting actions

**Idle:**
- NOOP (performs no action)

---

## References

*[Complete reference list from the original paper]*

---

**Document Structure:** This paper presents Multi-Agent Craftax (MAC), a JAX-based multi-agent reinforcement learning environment for studying social intelligence, tool sharing, and cooperation/competition in AI agents. The environment runs 100M training steps in under 1 hour on a single GPU and features 22 achievements requiring complex long-horizon planning.

**Key Contributions:**
1. First multi-agent Minecraft-like environment entirely in JAX
2. Framework for studying social learning, collaborative tool use, and mixed-motive interactions
3. Evidence that existing social learning methods are insufficient for long-horizon tasks
4. Discovery of implicit cooperation through tool sharing (90% of tool use is from other agents' tools)

**Main Findings:** While agents successfully share tools, they fail to benefit from social learning in the presence of experts, suggesting the need for more sophisticated algorithms to enable rapid skill acquisition from other agents.