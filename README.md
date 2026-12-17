# selfplay_tictactoe

## Deep Learning-to-Learn Robotic Control (Pieter Abbeel)

> Instead of programming robots to perform specific tasks, we should teach them how to learn new tasks quickly from
> experience. This is a shift from task-specific intelligence to general learning capabilities.

1. Problem: robots learn too slowly
    - Reinforcement learning and imitation learning have impressive results but typically require enormous amounts of
      training data and experimentation
    - **Question:** How can we make robots learn as efficiently as humans

2. Learning how to learn
    - Traditional machine learning:
        - Give an algorithm data
        - The algorithm learns to perform a task
    - Meta-learning:
        - Give an algorithm experience across many different tasks
        - The algorithm learns how to learn new tasks efficiently
        - **Train to become a better learner**
3. Learning from demonstrations (imitation learning)
    - Human demonstrates a task and the robot learns the underlying behaviour
4. Learning through trial and error (reinforcement learning)
    - Principle:
        - Robot performs an action
        - it observes the result
        - it receives feedback or a reward
        - it adjusts its behaviour
        - it repeats the process

## Continuous Adaptive via Meta-Learning in Nonstationary and Competitive Environments ([Article](https://arxiv.org/pdf/1710.03641))

**Main idea**: Applying meta-learning to robots and AI agents operating in environments that constantly change.
**Problem**: Most reinforcement learning algorithms assume that the environment remains relatively stable, but
real-world
environments are often dynamic.
**Proposal:** An intelligent agent should not simply learn a good strategy. It should learn how to adapt its strategy
when the environment changes.

### Traditional reinforcement learning struggles

Traditional reinforcement learning approaches often respond by collecting more data and retraining or fine-tuning their
policies. The problem is that this takes time. In competitive environments, the opponent may change again before the
robot has finished adapting.

**Nonstationary environment:** Learned strategy of a Robot works in an environment but fails in another.

### Solution: continuous adaption through meta-learning

Level of learning:

1. Learning a policy
2. Learning how to adapt the policy

During training:

1. agent experiences a task
2. collects a small amount of experience
3. updates its policy using gradient descent
4. evaluates whether the updated policy performs well on the next task
5. adjusts its initial policy and learning rates to improve future adaption

During execution:

1. agent starts with its learned policy
2. interacts with the environment
3. collects experience
4. updates its policy using its learned adaption procedure
5. repeats this as the environment continues changing

## Comparison of Learning to learn vs Continuous adaption

1. The central idea: learning through competition with yourself
   One of Pieter Abbeel's key ideas is that self-play can provide an almost unlimited source of learning experiences
   without requiring a human teacher or manually designed rewards for every situation.

The problem with conventional reinforcement learning is that an agent needs a useful reward signal to improve. If it
tries something and consistently fails, it may receive very little information about how to improve.

Self-play addresses this problem by putting two versions of an agent against each other.

- One version tries to win.
- The other version tries to win too.
- One succeeds and the other fails.
- The difference provides a learning signal.
  As the agents improve, they become increasingly challenging opponents for each other.

**Why does this work?**

The key is the automatic curriculum.
At the beginning, both agents are weak, so the competition is relatively easy. As they improve, they become more
challenging opponents.
The difficulty therefore increases naturally alongside the agents' abilities.
This solves an important problem in reinforcement learning: designing increasingly difficult training environments
manually.

Abbeel's broader vision is to extend this principle beyond games to robotics and other complex tasks.

## Conclusion:

> The most important insight from both research directions is that we don't necessarily need to program increasingly
> complex tasks to develop increasingly intelligent agents.

> Instead, we can create relatively simple environments in which agents compete, learn and continuously challenge one
> another.

Ideas:

1. Learning through competition: Agents generate their own training experiences and feedback.
2. Emergent complexity: Sophisticated strategies and behaviours can arise from simple objectives.

# Temporal-Difference (TD) Learning,

TD learning is a fundamental reinforcement learning technique. It allows an agent to learn how good a particular
situation is by comparing its current prediction with what actually happens next.

The algorithm:

1. Observe the current state
2. Perform an action
3. Observe the reward and next state
4. Calculate the TD error
5. Update the value estimate
6. Repeat

TD learning combines two ideas:

- Learning from actual rewards.
- Learning from estimates of future rewards.
  This is called bootstrapping: the agent uses its own current estimates to improve its previous estimates.

**Takeaway:** TD learning allows an agent to continuously improve its predictions based on new experiences. Combined
with self-play, it allows competing agents to learn and improve through repeated interactions without requiring a human
to teach them every move.