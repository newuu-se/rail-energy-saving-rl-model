"""ERL: reinforcement learning for train energy saving on NeTrainSim.

The package is layered; each layer imports only from the layers above it in this list:

    config      settings from the environment / .env, paths, hyperparameters
    route       the route and trains files (links, geometry, trips)
    simulator   the NeTrainSim subprocess and its JSON protocol
    env         the Gymnasium environment: actions, reward, observation, pace schedule
    agent       the PPO policy, the batch-baseline advantage, checkpoints, training
    evaluation  driving whole trips: one policy, constant-target baselines
    analysis    studies on top of evaluated trips: reward theory, speed plan, driver
    plotting    charts and the comparison table
    cli         the command-line application (python main.py <command>)
"""
