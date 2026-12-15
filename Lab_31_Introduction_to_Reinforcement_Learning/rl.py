import gymnasium as gym

# Agent interacts with the FrozenLake environment
env = gym.make("FrozenLake-v1", is_slippery=False)
env.action_space.seed(42)

print("Initial State and Environment")
state, info = env.reset(seed=42)
print("Initial State:", state)
print("Info:", info)

print("\nSingle Random Action")
action = env.action_space.sample()
new_state, reward, terminated, truncated, info = env.step(action)
print("Action taken:", action)
print("New State:", new_state)
print("Reward:", reward)
print("Episode Done:", terminated or truncated)

print("\nRandom Agent - Five Steps")
state, info = env.reset(seed=42)
for step in range(5):
    action = env.action_space.sample()
    state, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    print(f"Step {step}: Action: {action}, New State: {state}, Reward: {reward}, Done: {done}")
    if done:
        break

print("\nKnown Path to the Goal")
state, info = env.reset(seed=42)
for step, action in enumerate([2, 2, 1, 1, 1, 2]):
    state, reward, terminated, truncated, info = env.step(action)
    print(f"Step {step}: Action: {action}, New State: {state}, Reward: {reward}, Done: {terminated or truncated}")
    if terminated or truncated:
        break

env.close()
