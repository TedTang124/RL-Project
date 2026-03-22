# main.py
import argparse
import os
import random

import numpy as np

from agents.val_iter_agent import ValueIterationAgent
from environment.connect4 import Connect4Env
from visualisation.renderer import MatplotlibRenderer


def load_or_train_vi_agent(weights_path):
    if os.path.exists(weights_path):
        print(f"Loading pretrained VI agent from {weights_path}...")
        try:
            agent = ValueIterationAgent.load(weights_path)
            print("Loaded pretrained VI agent.")
            return agent
        except (OSError, EOFError, pickle.PickleError, ValueError) as exc:
            print(f"Failed to load pretrained VI agent: {exc}")
            print("Recomputing and replacing the weights file...")

    print("No pretrained VI weights found. Computing value function via Value Iteration...")
    agent = ValueIterationAgent(
        gamma=1.0,
        theta=1e-4,
        max_states=800000,
        max_iterations=12,
        progress_interval=10,
        agent_player=1,
    )

    weights_dir = os.path.dirname(weights_path)
    if weights_dir:
        os.makedirs(weights_dir, exist_ok=True)

    agent.save(weights_path)

    print(f"Saved pretrained VI agent to {weights_path}.")
    return agent


def play_game(agent, opponent="random"):
    env = Connect4Env()
    env.reset()
    renderer = MatplotlibRenderer(pause=0.3)

    done = False
    step = 0

    while not done:
        step += 1
        renderer.render(env.board, current_player=env.current_player,
                        episode=1, step=step)

        if env.current_player == 1:
            # Agent plays as player 1
            action = agent.predict(env.board)
        else:
            if opponent == "random":
                legal = env.available_actions()
                action = random.choice(legal)
            else:
                legal = env.available_actions()
                action = None
                while action not in legal:
                    action = renderer.wait_for_action()
                    if action is None:
                        continue
                    if action not in legal:
                        print(f"Illegal move {action}, select an empty cell.")

        _, reward, done, info = env.step(action)

    # final state
    renderer.render(env.board, current_player=env.current_player,
                    episode=1, step=step)

    print("Final board:")
    print(env.board)
    print("Winner:", info["winner"])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--opponent", choices=["random", "human"], default="random")
    parser.add_argument("--weights", default="weights/vi_agent.pkl")
    args = parser.parse_args()

    agent = load_or_train_vi_agent(args.weights)
    play_game(agent, opponent=args.opponent)

if __name__ == "__main__":
    main()
