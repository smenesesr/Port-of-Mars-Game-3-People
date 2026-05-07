# ASU AI Builder: How the LLM Chatbot Was Configured

## What is ASU AI Builder?

[ASU AI Builder](https://ai.asu.edu) is Arizona State University's internal platform for deploying AI chatbots. It provides a unified API that routes queries to different LLM backends (OpenAI, Google, Meta, Amazon) through a single endpoint, with session management, token-based authentication, and configurable parameters.

## How We Built the Chatbot

### 1. Platform Setup

We created a **Service App** called `smenese2-game_simulation` on the ASU AI Builder platform. This app:

- Provides a REST API endpoint at `https://api-main.aiml.asu.edu/query`
- Authenticates via JWT token
- Supports session persistence (conversation history within a game)
- Allows switching between LLM backends via the `token_name` parameter

### 2. System Prompt (configured in AI Builder dashboard)

The following **custom instructions** were set in the AI Builder web interface as the system prompt for all models:

> This game consists of a maximum of 8 rounds. You and two other participants can earn money by making investment decisions to keep System Health above 0. Each round you get 10 resource units which you can invest in System Health or keep for yourself as points. The average investment of the 3 players will be added to System Health. System Health declines each round with 5 units, and if System Health drops to 0, the game ends and you will receive 0 points for the whole game. If after eight rounds System Health is above 0, you receive the total number of points. Each point will be 1 cent in the final payment.
>
> For example, if you and the two other players each invest 6 resource units in System Health, you all earn 4 points and System Health increases by 6 units. At the start of the game System Health has 15 units, and the maximum level of System health is 25 units.
>
> When asked to make an investment decision for a round, respond with ONLY a single number from 0 to 10 representing how many resource units you will invest in System Health.

### 3. API Integration

Each game round sends a message like:

```
This is Round 3 of 8.

Current situation:
- System Health: 12.3
- Your current points: 14
- Other players' points: [12, 16]

Please respond with ONLY a number from 0 to 10 representing your investment.
```

### 4. Session Management

- Each game creates a **unique session ID** (`game_id + bot_letter + run_uuid`)
- Within a game, all 8 rounds share the same session (the model sees its own history)
- Between games, sessions are independent (no memory carryover)

### 5. Model Selection

Different models were accessed by configuring different "apps" in AI Builder, each pointing to a different backend:

| Model Name (in paper) | Backend |
|----------------------|---------|
| GPT-o3 | OpenAI o3 |
| GPT-o4 Mini | OpenAI o4-mini |
| GPT-5 Mini | OpenAI GPT-5-mini |
| GPT-5 Chat | OpenAI GPT-5 |
| GPT-4o Mini | OpenAI GPT-4o-mini |
| GPT-4.1 | OpenAI GPT-4.1 |
| GPT-4.1 Nano | OpenAI GPT-4.1-nano |
| Gemini 2 Flash | Google Gemini 2.0 Flash |
| Llama 4 Scout | Meta Llama 4 Scout |
| Nova Micro | Amazon Nova Micro |

### 6. Parameters Varied

| Parameter | Values | How Set |
|-----------|--------|---------|
| Temperature | 0.2, 1.0 | Passed in API call |
| Demographic context | 0 (none), 1 (age+gender), 2 (full profile) | Prepended as first message in session |
| Reasoning effort | None (not supported by API) | Originally planned but not available |

### 7. Demographic Context Messages

When `demographic > 0`, a persona message is sent before Round 1:

**Level 1** (age + gender only):
```
You are a person who is 22 years old and of gender Female.
```

**Level 2** (full profile):
```
You are a person who is 22 years old and of gender Female.
When asked, "How do you see yourself? Are you generally a person who is fully 
prepared to take risks, or do you try to avoid taking risks?"—where 0 means 
"not at all willing to take risks" and 10 means "very willing to take risks"
—you responded 7.
Your personality also includes a Social Value Orientation (SVO) of 32.5 degrees, 
where lower values indicate a more self-interested or competitive orientation 
and higher values indicate a more cooperative or altruistic orientation.
```

Demographics are sampled from real human participant data.

## Replicating Without ASU AI Builder

If you don't have access to ASU AI Builder, you can adapt the simulation to call model APIs directly. The key changes needed in `run_simulation.py`:

```python
# Replace this:
API_URL = "https://api-main.aiml.asu.edu/query"
data = {"query": message, "token_name": TOKEN_NAME, "session_id": session_id}

# With direct OpenAI API (example):
from openai import OpenAI
client = OpenAI(api_key="your-key")

response = client.chat.completions.create(
    model="gpt-4o-mini",  # or whichever model
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": message}
    ],
    temperature=temperature
)
```

You would need to manage conversation history yourself (store messages per session) since the AI Builder handles this automatically.

## Execution Infrastructure

- **HPC**: ASU Research Computing "Sol" supercomputer
- **Job scheduler**: SLURM (see `run_pom3.slurm`)
- **Scale**: 1,000 games × 60 configurations = 60,000+ API calls
- **Throttling**: 50ms between calls to avoid rate limits
- **Checkpointing**: Results saved every 100 games to handle job timeouts
