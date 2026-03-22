# Reinforcement-Learning---Tic-Tac-Toe

## Code Structure :>

### agents
#### val_iter_agent
RL agent using value iteration

### environment
#### connect4.py
Environment with game rules for connect 4 (4x4)

### mdp
#### connect4_mdp.py
Markov decision process for agent

### training
#### evaluatiion.py
Evaluation of performance vs random/heuristic opponents
#### train_val_iter.py
Self-play loop for the agent to train

### utils
#### logging_utils.py
Plot learning curves etc.

### visualisation
#### renderer.py
Matplotlib visualisation for agent

### main.py
Main running code

###  Play against a Random Computer
```bash
python main.py --mode play --agent q --opponent random
```

###  Play against Q-Learning Agent (Human vs AI)
```bash
python main.py --mode play --agent q --opponent human
```

###  Play against Value Iteration Agent (Human vs AI)
```bash
python main.py --mode play --agent vi --opponent human
```

### Compare Agents (Run Multiple Matches)
```bash
python main.py --mode compare --n_games 1000
```

## Training
### Train Q-Learning (Recommended Parameters)
```bash
python -u -m training.train_q_learning \
--episodes 15000 \
--alpha 0.5 \
--gamma 0.99 \
--epsilon_decay 0.999 \
--epsilon_end 0.1 \
--eval_every 1000 \
--eval_games 50
```

### Train and Save Value Iteration Agent
```bash
python -m training.train_val_iter \
--weights_out weights/vi_agent.pkl
```

###  Train Q-Learning vs VI Agent
```bash
python -u -m training.train_q_learning \
--episodes 15000 \
--alpha 0.5 \
--gamma 0.99 \
--epsilon_decay 0.999 \
--epsilon_end 0.1 \
--eval_every 1000 \
--eval_games 50 \
--opponent vi \
--weights_out weights/q_table_vs_vi.pkl \
--log_out logs/qlearn_vs_vi.csv
```

### Train Q-Learning vs Random Opponent
```bash
python -u -m training.train_q_learning \
--episodes 15000 \
--alpha 0.5 \
--gamma 0.99 \
--epsilon_decay 0.999 \
--epsilon_end 0.1 \
--eval_every 1000 \
--eval_games 50 \
--opponent random \
--weights_out weights/q_table.pkl \
--log_out logs/qlearn_winrate.csv
```

### Full Training (Best Performance)
```bash
python -m training.train_q_learning \
--episodes 500000 \
--opponent curriculum
```

### Fast Traning (Quick Test)
```bash
python -m training.train_q_learning \
--episodes 50000 \
--opponent random
```

### Play Against Your Trained Agent
```bash
python main.py --mode play --agent q --opponent human
```

### Compare Agents
```bash
python main.py --mode compare
```
