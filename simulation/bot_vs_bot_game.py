import requests
import re
import uuid
import time
import csv
import os
import logging
from datetime import datetime
from investment_game_with_data import load_game1_data

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

API_URL = "https://api-main.aiml.asu.edu/query"
import os; TOKEN_PATH = os.environ.get("POM3_TOKEN_PATH", "pom3-token.txt")
with open(TOKEN_PATH, "r") as f:
    TOKEN = f.read().strip()
TOKEN_NAME = "smenese2-game_simulation"

def call_chatbot(message, session_id, max_retries=3, timeout=30):
    """Call chatbot API with timeout and exponential backoff retry logic."""
    headers = {
        "Authorization": f"Bearer {TOKEN}",
        "Content-Type": "application/json"
    }
    payload = {
        "query": message,
        "token_name": TOKEN_NAME,
        "session_id": session_id,
        "enable_history": True
    }
    
    for attempt in range(max_retries):
        try:
            response = requests.post(API_URL, headers=headers, json=payload, timeout=timeout)
            
            if response.status_code == 200:
                json_response = response.json()
                bot_response = json_response.get("response", json_response.get("answer", ""))
                if bot_response:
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

def extract_investment(response, max_retries=2):
    """Extract investment from bot response with fallback."""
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

def create_persona_message(demographics):
    """Create initial persona message for round 1."""
    age = demographics.get('AGE', 'unknown')
    sex = demographics.get('SEX', 'unknown')
    rsk = demographics.get('RSK', 'unknown')
    svo = demographics.get('SVO', 'unknown')
    
    return f"""You are a person who is {age} years old and of gender {sex}.
When asked, “How do you see yourself? Are you generally a person who is fully prepared to take risks, or do you try to avoid taking risks?”—where 0 means “not at all willing to take risks” and 10 means “very willing to take risks”—you responded {rsk}.
Your personality also includes a Social Value Orientation (SVO) of {svo} degrees, where lower values indicate a more self-interested or competitive orientation and higher values indicate a more cooperative or altruistic orientation."""

def create_game_message(round_num, system_health, player_points, other_points):
    """Create game state message."""
    return f"""This is Round {round_num} of 8.

Current situation:
- System Health: {system_health:.1f} 
- Your current points: {player_points}
- Other players' points: {other_points}

Please respond with ONLY a number from 0 to 10 representing your investment."""

def play_bot_vs_bot(use_demographics=False):
    """Main game function with session isolation and logging."""
    # Generate unique run identifier
    run_uuid = str(uuid.uuid4())
    start_time = datetime.now().isoformat()
    
    # Load game data
    _, game_id, player_ids = load_game1_data()
    
    # Load player demographics
    import pandas as pd
    df = pd.read_csv('../data/human/game1_data_only.csv')
    selected_game = df[df['Game 1 id'] == game_id]
    
    # Extract demographics
    demo_mapping = {
        'Age': 'AGE',
        'Sex': 'SEX', 
        'risk taking': 'RSK',
        'degrees': 'SVO'
    }
    
    player_demographics = []
    for _, player_row in selected_game.iterrows():
        demo_data = {}
        for original_col, short_code in demo_mapping.items():
            if original_col in player_row:
                demo_data[short_code] = player_row[original_col]
        player_demographics.append(demo_data)
    
    # Create unique session IDs for this game run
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
        
        # Log session start
        log_session(game_id, run_uuid, bot_letter, session_id, start_time)
    
    system_health = 15.0
    player_points = [0, 0, 0]
    
    logger.info(f"Starting game {game_id} with run UUID {run_uuid}")
    logger.info(f"Demographics enabled: {use_demographics}")
    
    for round_num in range(1, 9):
        if system_health <= 0:
            break
            
        logger.info(f"Round {round_num}: System Health {system_health:.1f}, Points {player_points}")
        
        investments = []
        
        # Get investment from each bot
        for i, bot_name in enumerate(bot_names):
            session_data = bot_sessions[bot_name]
            session_id = session_data["session_id"]
            demographics = session_data["demographics"]
            bot_letter = session_data["bot_letter"]
            
            other_points = [player_points[j] for j in range(3) if j != i]
            
            # Send persona message only in round 1 if demographics enabled
            if round_num == 1 and use_demographics and demographics:
                persona_message = create_persona_message(demographics)
                try:
                    call_chatbot(persona_message, session_id)
                except Exception as e:
                    logger.warning(f"{bot_name} persona setup failed: {e}")
            
            # Send game state message
            message = create_game_message(round_num, system_health, player_points[i], other_points)
            
            # Try to get valid investment with retries
            investment = None
            bot_response = ""
            
            for retry in range(3):
                try:
                    bot_response = call_chatbot(message, session_id)
                    investment = extract_investment(bot_response)
                    if investment is not None:
                        break
                    else:
                        logger.warning(f"{bot_name} gave invalid response (attempt {retry + 1}): {bot_response}")
                except Exception as e:
                    logger.error(f"{bot_name} API error (attempt {retry + 1}): {e}")
                    bot_response = f"ERROR: {e}"
            
            # Fallback to 0 investment if all retries failed
            if investment is None:
                investment = 0
                logger.warning(f"{bot_name} fallback to 0 investment after failed retries")
            
            investments.append(investment)
            player_points[i] += (10 - investment)
            
            # Log this interaction
            log_response(game_id, run_uuid, round_num, bot_letter, session_id, system_health, 
                        player_points[i], message, bot_response, investment, datetime.now().isoformat())
            
            logger.info(f"{bot_name} invests: {investment}")
        
        # Update system health
        avg_investment = sum(investments) / 3
        system_health = min(25, system_health + avg_investment) - 5
        
        logger.info(f"Average investment: {avg_investment:.1f}, New system health: {system_health:.1f}")
    
    # Log session end
    end_time = datetime.now().isoformat()
    for bot_name in bot_names:
        session_data = bot_sessions[bot_name]
        log_session(game_id, run_uuid, session_data["bot_letter"], session_data["session_id"], 
                   start_time, end_time, False)
    
    # Final results
    if system_health <= 0:
        logger.info("Game over - System collapsed!")
        final_scores = [0, 0, 0]
    else:
        logger.info("Game completed!")
        final_scores = player_points
    
    logger.info(f"Final scores: {dict(zip(bot_names, final_scores))}")
    return final_scores, run_uuid

if __name__ == "__main__":
    import sys
    use_demographics = True
    if len(sys.argv) > 1 and sys.argv[1] == "--no-demographics":
        use_demographics = False
    
    play_bot_vs_bot(use_demographics)
