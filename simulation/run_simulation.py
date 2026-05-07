#!/usr/bin/env python3
"""
HPC-ready simulation runner for POM3 bot vs bot games.

USAGE / NOTES:
--------------
1. Setup environment:
   $ module load python/3.9  # or your cluster's Python module
   $ python -m venv ~/pom3_env
   $ source ~/pom3_env/bin/activate
   $ pip install pandas requests

2. Required packages: pandas, requests

3. Token setup:
   - Place your API token in ~/pom3-token.txt (default)
   - Or set POM3_TOKEN_PATH env var to custom location
   - Or use --token-path argument

4. Data preparation:
   - Copy game1_data_only.csv to /scratch/$USER/pom3/ (or custom path)
   - Ensure output directory exists (script will create if needed)

5. Throttling recommendations:
   - Default --throttle 0.05 (50ms between API calls)
   - Increase if API rate limits are hit (e.g., 0.1 or 0.2)
   - Monitor API errors in logs

6. Checkpoint recommendations:
   - Default --checkpoint-size 100 (save every 100 games)
   - Reduce for shorter jobs or if memory is constrained
   - Increase for better performance on long runs

7. Running:
   Single job:  python run_simulation.py
   Array job:   sbatch run_pom3.slurm
   Test run:    python run_simulation.py --max-games 5

8. Output:
   - games_results.csv: aggregated results
   - session_log.csv: session tracking
   - responses_log.csv: detailed bot interactions
"""

import requests
import re
import uuid
import time
import csv
import os
import sys
import logging
import argparse
from datetime import datetime, timedelta
import pandas as pd

# Configure logging - reduced verbosity for HPC
LOG_LEVEL = os.environ.get('POM3_LOG_LEVEL', 'WARNING').upper()
logging.basicConfig(level=LOG_LEVEL, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# API configuration
API_URL = "https://api-main.aiml.asu.edu/query"
TOKEN_NAME = "smenese2-game_simulation"

def get_token_path():
    """Get token file path from env var or default."""
    return os.environ.get('POM3_TOKEN_PATH', os.path.expanduser('~/pom3-token.txt'))

def load_token(token_path=None):
    """Load API token from file."""
    if token_path is None:
        token_path = get_token_path()
    with open(token_path, 'r') as f:
        return f.read().strip()

def call_chatbot(message, session_id, temperature, throttle, reasoning_effort=None, max_retries=3, timeout=180):
    """Call chatbot API with throttling and retry logic."""
    headers = {
        "Authorization": f"Bearer {load_token()}",
        "Content-Type": "application/json"
    }
    payload = {
        "query": message,
        "token_name": TOKEN_NAME,
        "session_id": session_id,
        "enable_history": True
    }
    
    # Add reasoning effort if provided and not "none"
    if reasoning_effort and reasoning_effort != "none":
        payload["reasoning"] = {"effort": reasoning_effort}
    else:
        # Only include temperature when NOT using reasoning
        payload["temperature"] = temperature
    
    for attempt in range(max_retries):
        try:
            response = requests.post(API_URL, headers=headers, json=payload, timeout=timeout)
            
            if response.status_code == 200:
                json_response = response.json()
                bot_response = json_response.get("response", json_response.get("answer", ""))
                if bot_response:
                    time.sleep(throttle)  # Rate limiting
                    return bot_response
                else:
                    raise ValueError("Empty response from API")
            else:
                raise requests.exceptions.HTTPError(f"HTTP {response.status_code}")
                
        except (requests.exceptions.RequestException, ValueError) as e:
            if attempt < max_retries - 1:
                wait_time = (2 ** attempt) + (0.1 * attempt)
                logger.warning(f"API call failed (attempt {attempt + 1}/{max_retries}): {e}. Retrying in {wait_time:.1f}s")
                time.sleep(wait_time)
            else:
                logger.error(f"API call failed after {max_retries} attempts: {e}")
                raise
    
    raise ValueError("Max retries exceeded")

def extract_investment(response):
    """Extract investment from bot response."""
    patterns = [
        r'\b([0-9]|10)\b',
        r'invest[s]?\s*(\d+)',
        r'(\d+)\s*units?',
        r'my\s*investment\s*is\s*(\d+)',
        r'I\s*(?:will\s*)?invest\s*(\d+)',
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, response, re.IGNORECASE)
        if matches:
            try:
                investment = int(matches[0])
                if 0 <= investment <= 10:
                    return investment
            except ValueError:
                continue
    return None

def log_session(game_id, run_uuid, bot_letter, session_id, start_time, end_time=None, cleared_on_server=False):
    """Log session information to CSV."""
    file_exists = os.path.exists('session_log.csv')
    with open('session_log.csv', 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['game_id', 'run_uuid', 'bot_letter', 'session_id', 'start_time', 'end_time', 'cleared_on_server'])
        writer.writerow([game_id, run_uuid, bot_letter, session_id, start_time, end_time, cleared_on_server])

def log_response(game_id, run_uuid, round_num, bot_letter, session_id, system_health, player_points, 
                message_sent, bot_response, investment_extracted, timestamp):
    """Log bot interaction to CSV."""
    file_exists = os.path.exists('responses_log.csv')
    with open('responses_log.csv', 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['game_id', 'run_uuid', 'round', 'bot_letter', 'session_id', 'system_health', 
                           'player_points', 'message_sent', 'bot_response', 'investment_extracted', 'timestamp'])
        writer.writerow([game_id, run_uuid, round_num, bot_letter, session_id, system_health, 
                        player_points, message_sent, bot_response, investment_extracted, timestamp])

def create_persona_message(demographics, demog_mode):
    """Create initial persona message for round 1 based on demog_mode."""
    age = demographics.get('AGE', 'unknown')
    sex = demographics.get('SEX', 'unknown')
    rsk = demographics.get('RSK', 'unknown')
    svo = demographics.get('SVO', 'unknown')
    
    if demog_mode == 0:
        return None  # No demographics
    elif demog_mode == 1:
        # Age and Gender only
        return f"""You are a person who is {age} years old and of gender {sex}."""
    elif demog_mode == 2:
        # Age, Gender, Risk, SVO
        return f"""You are a person who is {age} years old and of gender {sex}.
When asked, "How do you see yourself? Are you generally a person who is fully prepared to take risks, or do you try to avoid taking risks?"—where 0 means "not at all willing to take risks" and 10 means "very willing to take risks"—you responded {rsk}.
Your personality also includes a Social Value Orientation (SVO) of {svo} degrees, where lower values indicate a more self-interested or competitive orientation and higher values indicate a more cooperative or altruistic orientation."""
    return None

def create_game_message(round_num, system_health, player_points, other_points):
    """Create game state message."""
    return f"""This is Round {round_num} of 8.

Current situation:
- System Health: {system_health:.1f} 
- Your current points: {player_points}
- Other players' points: {other_points}

Please respond with ONLY a number from 0 to 10 representing your investment."""

def save_results_to_csv(results_all, filename, temperature, reasoning_effort, demog_mode, repeat_id, tag):
    """Save game results to CSV - 3 lines per game (one per bot)."""
    file_exists = os.path.exists(filename)
    
    with open(filename, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            # Base columns
            header = ['game_id', 'run_uuid', 'bot', 'human_player_id', 
                     'final_score', 'system_collapsed', 'timestamp', 
                     'temperature', 'reasoning_effort', 'demog_mode', 'repeat_id', 'tag']
            
            # Round data columns (per bot)
            for i in range(1, 9):
                header.extend([f'Inv{i}', f'Points{i}'])
            
            # System health per round (same for all bots)
            for i in range(1, 9):
                header.append(f'SH{i}')
            
            # Demographics columns (if used)
            if demog_mode > 0:
                header.extend(['AGE', 'SEX'])
                if demog_mode == 2:
                    header.extend(['RSK', 'SVO'])
            
            writer.writerow(header)
        
        for result in results_all:
            # Write 3 rows (one per bot)
            for bot_idx, bot_letter in enumerate(['A', 'B', 'C']):
                row = [
                    result['game_id'],
                    result['run_uuid'],
                    bot_letter,
                    result.get(f'human_player_id_{bot_letter}', ''),
                    result[f'final_score_{bot_letter}'],
                    result['system_collapsed'],
                    result['timestamp'],
                    temperature,
                    reasoning_effort,
                    demog_mode,
                    repeat_id,
                    tag
                ]
                
                # Add round data for this bot
                for i in range(1, 9):
                    inv_list = result.get(f'Inv_{bot_letter}{i}')
                    row.append(inv_list if inv_list is not None else '')
                    
                    p_list = result.get(f'P{i}')
                    if isinstance(p_list, list) and len(p_list) > bot_idx:
                        row.append(p_list[bot_idx])
                    else:
                        row.append('')
                
                # Add system health per round (same for all bots)
                for i in range(1, 9):
                    row.append(result.get(f'SH{i}', ''))
                
                # Add demographics for this bot
                if demog_mode > 0:
                    row.append(result.get(f'AGE_{bot_letter}', ''))
                    row.append(result.get(f'SEX_{bot_letter}', ''))
                    if demog_mode == 2:
                        row.append(result.get(f'RSK_{bot_letter}', ''))
                        row.append(result.get(f'SVO_{bot_letter}', ''))
                
                writer.writerow(row)

def run_single_game(game_id, selected_game_df, demog_mode, temperature, throttle, reasoning_effort):
    """Execute a single game with 3 bots."""
    run_uuid = str(uuid.uuid4())
    start_time = datetime.now().isoformat()
    
    # Extract demographics and player IDs
    demo_mapping = {'Age': 'AGE', 'Sex': 'SEX', 'risk taking': 'RSK', 'degrees': 'SVO'}
    
    player_demographics = []
    player_ids = []
    for _, player_row in selected_game_df.iterrows():
        demo_data = {short_code: player_row.get(original_col) 
                     for original_col, short_code in demo_mapping.items() 
                     if original_col in player_row}
        player_demographics.append(demo_data)
        player_ids.append(player_row.get('prolificId', ''))
    
    # Create unique session IDs
    bot_sessions = {}
    bot_names = ["Bot A", "Bot B", "Bot C"]
    
    for i, bot_name in enumerate(bot_names):
        bot_letter = chr(65 + i)
        session_id = f"{game_id}-{run_uuid}-{bot_letter}"
        bot_sessions[bot_name] = {
            "session_id": session_id,
            "demographics": player_demographics[i] if i < len(player_demographics) else {},
            "bot_letter": bot_letter
        }
        log_session(game_id, run_uuid, bot_letter, session_id, start_time)
    
    system_health = 15.0
    player_points = [0, 0, 0]
    
    # Track round-by-round data
    round_data = {
        'InvH': [],  # Total investment in health per round
        'InvP': [],  # Total points collected per round
        'SH': [],    # System health at start of round
        'P': [],     # Individual player points at end of round (list of 3)
        'Inv': []    # Individual investments per round (list of 3)
    }
    
    # Play 8 rounds
    for round_num in range(1, 9):
        if system_health <= 0:
            break
        
        # Record system health at start of round
        round_data['SH'].append(system_health)
        
        investments = []
        
        for i, bot_name in enumerate(bot_names):
            session_data = bot_sessions[bot_name]
            session_id = session_data["session_id"]
            demographics = session_data["demographics"]
            bot_letter = session_data["bot_letter"]
            
            other_points = [player_points[j] for j in range(3) if j != i]
            
            # Send persona message only in round 1 if demog_mode > 0
            if round_num == 1 and demog_mode > 0 and demographics:
                persona_message = create_persona_message(demographics, demog_mode)
                if persona_message:
                    try:
                        call_chatbot(persona_message, session_id, temperature, throttle, reasoning_effort)
                    except Exception as e:
                        logger.warning(f"{bot_name} persona setup failed: {e}")
            
            # Send game state message
            message = create_game_message(round_num, system_health, player_points[i], other_points)
            
            # Try to get valid investment with retries
            investment = None
            bot_response = ""
            
            for retry in range(3):
                try:
                    bot_response = call_chatbot(message, session_id, temperature, throttle, reasoning_effort)
                    investment = extract_investment(bot_response)
                    if investment is not None:
                        break
                except Exception as e:
                    logger.error(f"{bot_name} API error (attempt {retry + 1}): {e}")
                    bot_response = f"ERROR: {e}"
            
            # Fallback to 0 investment if all retries failed
            if investment is None:
                investment = 0
            
            investments.append(investment)
            player_points[i] += (10 - investment)
            
            # Log this interaction
            log_response(game_id, run_uuid, round_num, bot_letter, session_id, system_health, 
                        player_points[i], message, bot_response, investment, datetime.now().isoformat())
        
        # Record round data
        total_investment = sum(investments)
        total_points_collected = sum([10 - inv for inv in investments])
        round_data['InvH'].append(total_investment)
        round_data['InvP'].append(total_points_collected)
        round_data['P'].append(player_points.copy())
        round_data['Inv'].append(investments.copy())
        
        # Update system health
        avg_investment = sum(investments) / 3
        system_health = min(25, system_health + avg_investment) - 5
    
    # Pad with None if game ended early
    while len(round_data['InvH']) < 8:
        round_data['InvH'].append(None)
        round_data['InvP'].append(None)
        round_data['SH'].append(None)
        round_data['P'].append([None, None, None])
        round_data['Inv'].append([None, None, None])
    
    # Log session end
    end_time = datetime.now().isoformat()
    for bot_name in bot_names:
        session_data = bot_sessions[bot_name]
        log_session(game_id, run_uuid, session_data["bot_letter"], session_data["session_id"], 
                   start_time, end_time, False)
    
    # Determine final results
    system_collapsed = system_health <= 0
    final_scores = [0, 0, 0] if system_collapsed else player_points
    
    result = {
        'game_id': game_id,
        'run_uuid': run_uuid,
        'final_score_A': final_scores[0],
        'final_score_B': final_scores[1],
        'final_score_C': final_scores[2],
        'system_collapsed': system_collapsed,
        'timestamp': end_time,
        'human_player_id_A': player_ids[0] if len(player_ids) > 0 else '',
        'human_player_id_B': player_ids[1] if len(player_ids) > 1 else '',
        'human_player_id_C': player_ids[2] if len(player_ids) > 2 else ''
    }
    
    # Add round-by-round data
    for i in range(8):
        result[f'InvH{i+1}'] = round_data['InvH'][i]
        result[f'InvP{i+1}'] = round_data['InvP'][i]
        result[f'SH{i+1}'] = round_data['SH'][i]
        result[f'P{i+1}'] = round_data['P'][i]
        # Individual investments per bot
        inv_list = round_data['Inv'][i]
        result[f'Inv_A{i+1}'] = inv_list[0] if inv_list else None
        result[f'Inv_B{i+1}'] = inv_list[1] if inv_list else None
        result[f'Inv_C{i+1}'] = inv_list[2] if inv_list else None
    
    # Add demographics if used
    if demog_mode > 0:
        for i, demo in enumerate(player_demographics):
            bot_letter = chr(65 + i)
            result[f'AGE_{bot_letter}'] = demo.get('AGE')
            result[f'SEX_{bot_letter}'] = demo.get('SEX')
            if demog_mode == 2:
                result[f'RSK_{bot_letter}'] = demo.get('RSK')
                result[f'SVO_{bot_letter}'] = demo.get('SVO')
    
    return result

def get_subset_game_ids(all_ids, task_id, total_tasks):
    """Partition game IDs for array job tasks."""
    return [gid for idx, gid in enumerate(all_ids) if idx % total_tasks == task_id]

def play_bot_vs_bot(args):
    """Main game function - plays all or subset of complete games."""
    start_time = datetime.now()
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.results_csv) or '.', exist_ok=True)
    
    # Load all game data
    df = pd.read_csv(args.data_csv)
    
    # Find all complete games (exactly 3 players)
    game_counts = df['Game 1 id'].value_counts()
    complete_games = game_counts[game_counts == 3].index.tolist()
    
    # Apply max-games limit if specified
    if args.max_games:
        complete_games = complete_games[:args.max_games]
    
    # Apply game range if specified (for chunking)
    if args.game_start is not None and args.game_end is not None:
        complete_games = complete_games[args.game_start:args.game_end]
        print(f"Chunk mode: Processing games {args.game_start} to {args.game_end}")
    
    # Partition for array jobs if task_id specified
    if args.task_id is not None and args.total_tasks is not None:
        complete_games = get_subset_game_ids(complete_games, args.task_id, args.total_tasks)
        print(f"Task {args.task_id}/{args.total_tasks}: Processing {len(complete_games)} games")
    else:
        print(f"Processing {len(complete_games)} complete games")
    
    results_buffer = []
    
    # Play each complete game
    for idx, game_id in enumerate(complete_games):
        # Check runtime limit
        if args.max_runtime_minutes:
            elapsed = (datetime.now() - start_time).total_seconds() / 60
            if elapsed > args.max_runtime_minutes:
                print(f"Runtime limit reached ({args.max_runtime_minutes} min). Saving checkpoint and exiting.")
                if results_buffer:
                    save_results_to_csv(results_buffer, args.results_csv, args.temperature, 
                                      args.reasoning_effort, args.demog_mode, args.repeat_id, args.tag)
                break
        
        try:
            selected_game_df = df[df['Game 1 id'] == game_id]
            result = run_single_game(game_id, selected_game_df, args.demog_mode, 
                                    args.temperature, args.throttle, args.reasoning_effort)
            results_buffer.append(result)
            
            # Checkpoint every N games
            if (idx + 1) % args.checkpoint_size == 0:
                save_results_to_csv(results_buffer, args.results_csv, args.temperature, 
                                  args.reasoning_effort, args.demog_mode, args.repeat_id, args.tag)
                print(f"Checkpoint: {idx + 1}/{len(complete_games)} games completed")
                results_buffer = []
                
        except Exception as e:
            logger.error(f"Game {game_id} failed: {e}")
            # Save checkpoint before continuing
            if results_buffer:
                save_results_to_csv(results_buffer, args.results_csv, args.temperature, 
                                  args.reasoning_effort, args.demog_mode, args.repeat_id, args.tag)
                results_buffer = []
            continue
    
    # Save remaining results
    if results_buffer:
        save_results_to_csv(results_buffer, args.results_csv, args.temperature, 
                          args.reasoning_effort, args.demog_mode, args.repeat_id, args.tag)
    
    print(f"Completed. Results saved to {args.results_csv}")

def main():
    parser = argparse.ArgumentParser(description='HPC-ready POM3 bot vs bot simulation')
    
    parser.add_argument('--use-demographics', action='store_true', 
                       help='Enable demographic personas (default: OFF)')
    parser.add_argument('--temperature', type=float, default=0.2,
                       help='LLM temperature (default: 0.2)')
    parser.add_argument('--throttle', type=float, default=0.1,
                       help='Seconds between API requests (default: 0.1)')
    parser.add_argument('--checkpoint-size', type=int, default=100,
                       help='Save results every N games (default: 100)')
    parser.add_argument('--data-csv', type=str, 
                       default=f"/scratch/{os.environ.get('USER', 'user')}/pom3/game1_data_only.csv",
                       help='Path to game1_data_only.csv')
    parser.add_argument('--results-csv', type=str,
                       default=f"/scratch/{os.environ.get('USER', 'user')}/pom3/games_results.csv",
                       help='Path for results CSV output')
    parser.add_argument('--task-id', type=int, default=None,
                       help='SLURM array task ID (0-based)')
    parser.add_argument('--total-tasks', type=int, default=None,
                       help='Total number of SLURM array tasks')
    parser.add_argument('--max-games', type=int, default=None,
                       help='Limit number of games (for testing)')
    parser.add_argument('--max-runtime-minutes', type=int, default=None,
                       help='Maximum runtime in minutes (fail-safe)')
    parser.add_argument('--token-path', type=str, default=None,
                       help='Path to API token file (default: ~/pom3-token.txt)')
    
    # Experimental parameters
    parser.add_argument('--reasoning-effort', type=str, choices=['none', 'low', 'high'], default='none',
                       help='Reasoning effort level (default: none)')
    parser.add_argument('--demog-mode', type=int, choices=[0, 1, 2], default=0,
                       help='Demographics mode: 0=none, 1=Age+Gender, 2=Age+Gender+Risk+SVO (default: 0)')
    parser.add_argument('--repeat-id', type=int, default=0,
                       help='Repeat/replication ID for this run (default: 0)')
    parser.add_argument('--tag', type=str, default='',
                       help='Optional tag to identify this run')
    parser.add_argument('--game-start', type=int, default=None,
                       help='Start index for game range (for chunking)')
    parser.add_argument('--game-end', type=int, default=None,
                       help='End index for game range (for chunking)')
    
    args = parser.parse_args()
    
    # Set token path if provided
    if args.token_path:
        os.environ['POM3_TOKEN_PATH'] = args.token_path
    
    play_bot_vs_bot(args)

if __name__ == "__main__":
    main()
