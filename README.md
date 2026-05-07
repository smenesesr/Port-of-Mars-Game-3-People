# LLM vs Human: Collaborative Investment Game

Comparing the strategic behavior of 10 Large Language Models against 832 human participants in a repeated collaborative investment game (public goods game variant).

## Overview

This project investigates whether LLMs can replicate human cooperative behavior in a social dilemma. Players (3 per team) choose how much to invest (0–10 tokens) into a shared system over 8 rounds. Keeping tokens earns individual points, but if the shared system health drops to zero, everyone loses everything.

### Key Findings

| Agent | Score | Failure Rate | Strategy |
|-------|-------|-------------|----------|
| GPT-o3 | 51.4 | 0.0% | Strategic end-game free-riding (invest R1-6, drop to 0 in R7-8) |
| GPT-o4 Mini | 51.3 | 0.0% | Same as GPT-o3 |
| GPT-5 Mini | 47.8 | 0.1% | Moderate end-game reduction |
| GPT-4o Mini | 41.7 | 8.3% | Steady moderate investment |
| **Human** | **33.9** | **5.3%** | **Reactive matching, gradual learning** |
| Llama 4 Scout | 27.2 | 0.0% | Over-investment (6→9.5) |
| GPT-4.1 Nano | 0.7 | 98.6% | Progressive collapse at Round 6 |
| Nova Micro | 28.7 | 37.7% | Early stopping |

## Repository Structure

```
├── data/
│   ├── human/              # Human participant data (N=832)
│   │   └── game1_data_only.csv
│   └── llm/                # LLM simulation results (10 models × 6 configs)
│       ├── gpto3/
│       ├── gpto4mini/
│       ├── gpt5mini/
│       ├── gpt5chat/
│       ├── gpt4omini/
│       ├── gpt41/
│       ├── gpt41nano/
│       ├── gemini2flash/
│       ├── llama4scout/
│       └── novamicro/
├── simulation/             # Game simulation code
│   ├── run_simulation.py   # Main HPC runner (1000 games per config)
│   ├── bot_vs_bot_game.py  # Core game logic
│   ├── investment_game_with_data.py  # Game with human data integration
│   ├── asu_chatbot_game.py # ASU AI Builder API integration
│   ├── run_pom3.slurm      # SLURM job script for HPC
│   └── ASU_AI_BUILDER.md   # How the LLM chatbot was configured
├── analysis/               # Analysis and visualization scripts
│   ├── analyze_human_behavior.py
│   ├── analyze_clusters_comparison.py
│   ├── analyze_team_dynamics.py
│   ├── analyze_llm_comparative.py
│   ├── analyze_nano_collapse.py
│   ├── analyze_gpto3.py
│   ├── cluster_human_investment_patterns.py
│   ├── find_optimal_clustering.py
│   ├── create_matrix_numbers_below.py
│   ├── create_matrix_6x10.py
│   └── create_60_config_overview.py
├── figures/                # Generated visualizations
└── requirements.txt
```

## Experimental Design

- **10 LLM models** tested across **60 configurations** (2 temperatures × 3 demographic contexts × 10 models)
- **1,000 games per configuration** = 61,284 total LLM simulation runs
- Each LLM plays as Player B alongside two human-data-driven partners (Players A and C)
- Human partners are sampled from real experimental data

### Configurations

| Parameter | Values |
|-----------|--------|
| Temperature | 0.2, 1.0 |
| Demographic context | None (0), Age+Gender (1), Full profile (2) |
| Models | GPT-o3, GPT-o4 Mini, GPT-5 Mini, GPT-5 Chat, GPT-4o Mini, GPT-4.1, GPT-4.1 Nano, Gemini 2 Flash, Llama 4 Scout, Nova Micro |

### Key Result: Temperature and demographics have negligible effect

Temperature (0.2 vs 1.0) produced <1 point difference. Demographic context produced <2 points difference. Model selection is the dominant factor.

## Human Behavioral Clusters

K-means clustering (K=4) on investment patterns + demographics identified:

1. **Steady Matchers** (30%): Match partner investment, moderate levels
2. **Aggressive Over-Contributors** (20%): High investment, compensate for low partners
3. **Smart Free-Riders** (26%): Low investment, benefit from high-investing partners
4. **Gradual Learners** (25%): Increase investment over time

## Replication

### Requirements

```bash
pip install -r requirements.txt
```

### Running the Analysis (fully replicable)

All analysis scripts can be run directly on the provided data:

```bash
cd analysis/
python analyze_human_behavior.py        # Human behavioral analysis
python analyze_clusters_comparison.py   # Cluster comparison
python analyze_llm_comparative.py       # LLM model comparison
python analyze_nano_collapse.py         # GPT-4.1 Nano failure analysis
```

### Running New Simulations (requires ASU AI Builder access)

The LLM simulations were run through the [ASU AI Builder](https://ai.asu.edu) platform. See [`simulation/ASU_AI_BUILDER.md`](simulation/ASU_AI_BUILDER.md) for details on how the chatbot was configured and how to adapt the code for direct API access.

```bash
# Requires ASU AI Builder token
cd simulation/
python run_simulation.py --model gpto3 --temperature 0.2 --demographic 0 --max-games 1000
```

## Data Format

### Human Data (`data/human/game1_data_only.csv`)

| Column | Description |
|--------|-------------|
| `G1-InvH1` to `G1-InvH8` | Player's investment per round (0-10) |
| `G1-InvP1` to `G1-InvP8` | Partner's investment per round |
| `G1-SH1` to `G1-SH8` | System health per round |
| `Age`, `Sex` | Demographics |
| `degrees` | Social Value Orientation (continuous) |
| `risk taking` | Risk preference |
| `Points Game 1` | Final score |
| `fail-1` | Whether the team failed (system collapsed) |

### LLM Data (`data/llm/{model}/games_results_temp{T}_dem{D}.csv`)

| Column | Description |
|--------|-------------|
| `Inv1` to `Inv8` | Bot investment per round |
| `SH1` to `SH8` | System health per round |
| `final_score` | Final score (0 if collapsed) |
| `temperature` | Temperature setting |
| `demographic` | Demographic context level |

## Infrastructure

- **Simulations**: ASU Research Computing (Sol supercomputer), SLURM job arrays
- **LLM API**: ASU AI Builder (https://api-main.aiml.asu.edu)
- **Human data**: Collected via behavioral experiment (N=849 raw, 832 complete)

## Citation

If you use this data or code, please cite:

```
[Citation pending publication]
```

## License

[TBD]
