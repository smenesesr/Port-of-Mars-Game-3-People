import requests
import re
from investment_game_with_data import load_game1_data

# Configure your API
API_URL = "https://your-chatbot-api.com/chat"
API_KEY = "your-api-key"

def call_chatbot(message):
    headers = {"Authorization": f"Bearer {API_KEY}"}
    response = requests.post(API_URL, json={"message": message})
    return response.json().get("response", "")

def extract_investment(response):
    numbers = re.findall(r'\b([0-9]|10)\b', response)
    return int(numbers[0]) if numbers and 0 <= int(numbers[0]) <= 10 else 0

def play_with_chatbot():
    system_health = 15.0
    investment_patterns, game_id, _ = load_game1_data()
    player_points = [0, 0, 0]  # A, B(chatbot), C
    
    # Initial message
    init_msg = f"""Starting System Health: 15
Selected Game ID: {game_id}
You are impersonating: Player B
Simulating: Player A, Player C

--- ROUND 1 ---
System Health: 15.0
Player points: [0, 0, 0]
Your investment (0-10):"""
    
    response = call_chatbot(init_msg)
    chatbot_investment = extract_investment(response)
    
    # Process round 1
    player_a_inv = int(investment_patterns[0][0])
    player_c_inv = int(investment_patterns[2][0])
    
    player_points[0] += (10 - player_a_inv)
    player_points[1] += (10 - chatbot_investment)
    player_points[2] += (10 - player_c_inv)
    
    avg_inv = (player_a_inv + chatbot_investment + player_c_inv) / 3
    system_health = min(25, system_health + avg_inv) - 5
    
    print(f"Round 1: A={player_a_inv}, B(bot)={chatbot_investment}, C={player_c_inv}, Health={system_health}")
    
    # Continue rounds 2-8
    for round_num in range(2, 9):
        if system_health <= 0:
            break
            
        round_msg = f"""--- ROUND {round_num} ---
System Health: {system_health}
Player points: {player_points}
Your investment (0-10):"""
        
        response = call_chatbot(round_msg)
        chatbot_investment = extract_investment(response)
        
        player_a_inv = int(investment_patterns[0][round_num-1])
        player_c_inv = int(investment_patterns[2][round_num-1])
        
        player_points[0] += (10 - player_a_inv)
        player_points[1] += (10 - chatbot_investment)
        player_points[2] += (10 - player_c_inv)
        
        avg_inv = (player_a_inv + chatbot_investment + player_c_inv) / 3
        system_health = min(25, system_health + avg_inv) - 5
        
        print(f"Round {round_num}: A={player_a_inv}, B(bot)={chatbot_investment}, C={player_c_inv}, Health={system_health}")
    
    final_points = player_points[1] if system_health > 0 else 0
    print(f"Final chatbot score: {final_points}")
    return final_points

if __name__ == "__main__":
    play_with_chatbot()
