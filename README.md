# Implementation-of-SARSA-Control-Algorithm-using-Gymnasium
## Name: PREM KUMAR S
## Reg.no: 212223240125
## Aim

To implement the **SARSA control algorithm** using the Gymnasium `FrozenLake-v1` environment and learn an action-value function that helps the agent select better actions for reaching the goal state while avoiding holes.

---

## Problem Statement

Implement the SARSA control algorithm in the Gymnasium FrozenLake-v1 environment. The agent must learn an effective action-selection policy through interaction with the environment. A customized 4×4 FrozenLake map is used with the starting position at state 5 and the goal position at state 15. The agent learns to navigate from the starting state to the goal while avoiding hole states.

## Software Requirements
```
Python 3.x
Jupyter Notebook / Google Colab
NumPy
Matplotlib
Gymnasium
```


## Environment Description

A customized 4×4 FrozenLake environment is used for the experiment.

The environment consists of safe frozen tiles (`F`), hole states (`H`), a starting state (`S`), and a goal state (`G`).

```text
F F H F
F S F F
H F F F
F F H G
```

## Theory

SARSA stands for:

$$
S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1}
$$

It updates the Q-value using the action actually selected in the next state.

The SARSA update rule is:

$$
Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha
\left[
R_{t+1} + \gamma Q(S_{t+1},A_{t+1}) - Q(S_t,A_t)
\right]
$$

Where:

| Symbol | Meaning |
|---|---|
| $S_t$ | Current state |
| $A_t$ | Current action |
| $R_{t+1}$ | Reward received after taking action $A_t$ |
| $S_{t+1}$ | Next state |
| $A_{t+1}$ | Next action selected using the current policy |
| $\alpha$ | Learning rate |
| $\gamma$ | Discount factor |
| $Q(s,a)$ | Action-value function |

---

## Epsilon-Greedy Policy

SARSA uses an epsilon-greedy policy for action selection.

With probability $\epsilon$, the agent explores by selecting a random action.

With probability $1-\epsilon$, the agent exploits by selecting the action with the highest Q-value.

$$
a =
\begin{cases}
\text{random action}, & \text{with probability } \epsilon \\
\arg\max_a Q(s,a), & \text{with probability } 1-\epsilon
\end{cases}
$$

---


## Algorithm

1. Create the customized FrozenLake environment.
2. Initialize the Q-table with zeros.
3. Set the learning rate α, discount factor γ, and exploration parameters.
4. Reset the environment at the beginning of every episode.
5. Select the initial action using the epsilon-greedy policy.
6. Execute the selected action.
7. Observe the next state and reward.
8. If the episode has not terminated, select the next action using the same epsilon-greedy policy.
9. Update the Q-value using the SARSA update equation.
10. Move to the next state and action.
11. Repeat until the episode terminates or the maximum number of steps is reached.
12. Decrease epsilon gradually to reduce exploration.
13. Repeat the process for 10,000 episodes.
14. Extract the learned policy from the final Q-table.
15. Calculate the state-value function and average reward.
16. Plot the learning curve.

## Python Program

```

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
env = gym.make("FrozenLake-v1", is_slippery=True)

n_states = env.observation_space.n
n_actions = env.action_space.n
# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------

num_episodes = 10000
max_steps_per_episode = 100

alpha = 0.1          # Learning rate
gamma = 0.99         # Discount factor

epsilon = 1.0        # Initial exploration rate
epsilon_min = 0.05
epsilon_decay = 0.9995
Q = np.zeros((n_states, n_actions))


# -------------------------------------------------
# Epsilon-Greedy Action Selection
# -------------------------------------------------

def epsilon_greedy_action(state, epsilon):
    """
    Selects an action using epsilon-greedy strategy.
    """
    if np.random.random() < epsilon:
        return env.action_space.sample()
    else:
        return int(np.argmax(Q[state]))
# -------------------------------------------------
# SARSA Training
# -------------------------------------------------

episode_rewards = []

for episode in range(num_episodes):

    state, info = env.reset()

    action = epsilon_greedy_action(state, epsilon)

    total_reward = 0

    for step in range(max_steps_per_episode):

        next_state, reward, terminated, truncated, info = env.step(action)

        total_reward += reward

        if terminated:
            Q[state, action] += alpha * (
                reward - Q[state, action]
            )
            break

        next_action = epsilon_greedy_action(next_state, epsilon)

        target = reward + gamma * Q[next_state, next_action]

        Q[state, action] += alpha * (
            target - Q[state, action]
        )

        state = next_state
        action = next_action

        if truncated:
            break

    episode_rewards.append(total_reward)

    epsilon = max(
        epsilon_min,
        epsilon * epsilon_decay
    )


# -------------------------------------------------
# Display Functions
# -------------------------------------------------

def print_value_function(values):
    print("\nEstimated State-Value Function:")
    print(np.round(values.reshape(4, 4), 3))


def print_policy(policy):
    action_symbols = {
        0: "L",
        1: "D",
        2: "R",
        3: "U"
    }

    policy_grid = np.array(
        [action_symbols[action] for action in policy]
    ).reshape(4, 4)

    print("\nLearned Policy:")
    print(policy_grid)


# -------------------------------------------------
# Output
# -------------------------------------------------
state_values = np.max(Q, axis=1)

learned_policy = np.argmax(Q, axis=1)
print("\nFinal Q-table:")
print(np.round(Q, 3))
print("NAME:PREM KUMAR S\nREGNO:212223240125")
print_value_function(state_values)
print_policy(learned_policy)

average_reward = np.mean(episode_rewards[-1000:])
print("\nAverage reward over last 1000 episodes:", average_reward)
```
---

## Output:
<img width="1100" height="613" alt="image" src="https://github.com/user-attachments/assets/4abeccfe-1c12-4d1a-a929-80028acacaed" />
<img width="1070" height="703" alt="image" src="https://github.com/user-attachments/assets/a4bc69e5-e686-4913-b5b8-0997917b01c8" />





## Result

The SARSA control algorithm was successfully implemented using the Gymnasium FrozenLake-v1 environment. The agent learned an action-value function and an epsilon-greedy policy for navigating from state 5 to the goal state 15 while avoiding the hole states. The learned Q-table and policy demonstrate the agent's ability to select suitable actions based on its experience.


## Inference

The experiment shows that SARSA can learn an effective control policy through trial-and-error interaction with the environment. With a fixed epsilon, the exploration rate remains constant throughout training, whereas with epsilon decay, exploration is high initially and gradually decreases as training progresses. In this experiment, epsilon decay allows the agent to explore different actions in the beginning and increasingly exploit the learned Q-values later. This helps the agent learn a suitable path toward the goal while avoiding the holes in the customized FrozenLake environment.


