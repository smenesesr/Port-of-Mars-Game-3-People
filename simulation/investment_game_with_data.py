import pandas as pd
import random

def load_game1_data():
    # Load the cleaned Game 1 dataset
    df = pd.read_csv('../data/human/game1_data_only.csv')
    
    # Sort by Game 1 ID
    df = df.sort_values('Game 1 id')
    
    # Group by Game 1 ID to find complete games (3 players each)
    games = df.groupby('Game 1 id')
    complete_games = {game_id: group for game_id, group in games if len(group) == 3}
    
    print(f"Found {len(complete_games)} complete games with 3 players each")
    
    # Select a random complete game
    #selected_game_id = random.choice(list(complete_games.keys()))
    selected_game_id = 465  # Uncomment to use specific game ID
    selected_game = complete_games[selected_game_id]
   # selected_game = complete_games[465]        

    # Extract investment patterns for the 3 players
    investment_columns = [f'G1-InvH{i}' for i in range(1, 9)]
    investment_patterns = selected_game[investment_columns].values.tolist()
    
    return investment_patterns, selected_game_id, selected_game['prolificId'].tolist()

def simulate_with_player_choice(player_to_impersonate=0):
    system_health = 15
    max_health = 25
    max_rounds = 8
    players = ['Player A', 'Player B', 'Player C']
    
    # Load real Game 1 investment patterns from players who played together
    investment_patterns, game_id, player_ids = load_game1_data()
    
    print("=== INVESTMENT GAME SIMULATION (Player Choice Mode) ===")
    print(f"Starting System Health: {system_health}")
    print(f"Selected Game ID: {game_id}")
    print(f"You are impersonating: {players[player_to_impersonate]}")
    print(f"Simulating: {', '.join([players[i] for i in range(3) if i != player_to_impersonate])}\n")
    
    player_points = [0, 0, 0]
    investment_vectors = []
    
    for round_num in range(1, max_rounds + 1):
        print(f"--- ROUND {round_num} ---")
        print(f"System Health: {system_health:.1f}")
        print(f"Player points: {player_points}")
        
        investments = []
        for i, player in enumerate(players):
            if i == player_to_impersonate:
                investment = int(input(f"Your investment (0-10): "))
            else:
                investment = int(investment_patterns[i][round_num - 1])
                print(f"{player} invests: {investment} units")
            
            investments.append(investment)
            player_points[i] += (10 - investment)
        
        investment_vectors.append(investments.copy())
        
        # Calculate system health change
        avg_investment = sum(investments) / len(investments)
        system_health += avg_investment
        system_health = min(system_health, max_health)
        system_health -= 5
        
        print(f"Investments: {investments}")
        print(f"Average investment: {avg_investment:.1f}\n")
        
        if system_health <= 0:
            print("GAME OVER - System Health reached 0!")
            return investment_vectors, [0, 0, 0], investment_patterns, game_id
    
    if system_health > 0:
        print("GAME COMPLETED SUCCESSFULLY!")
        print(f"Final System Health: {system_health:.1f}")
        print(f"Final points: {player_points}")
        return investment_vectors, player_points, investment_patterns, game_id
    else:
        return investment_vectors, [0, 0, 0], investment_patterns, game_id

def simulate_investment_game():
    system_health = 15
    max_health = 25
    max_rounds = 8
    players = ['Player A', 'Player B', 'Player C']
    
    # Load real Game 1 investment patterns from players who played together
    investment_patterns, game_id, player_ids = load_game1_data()
    
    print("=== INVESTMENT GAME SIMULATION (Using Game 1 Data) ===")
    print(f"Starting System Health: {system_health}")
    print(f"Selected Game ID: {game_id}")
    print(f"Player IDs: {player_ids}")
    print("Using 3 players who actually played together\n")
    
    player_points = [0, 0, 0]
    investment_vectors = []
    
    for round_num in range(1, max_rounds + 1):
        print(f"--- ROUND {round_num} ---")
        print(f"System Health: {system_health:.1f}")
        print(f"Player points: {player_points}")
        print(f"Available to invest: 10 units each\n")
        
        # Get investments from the selected patterns
        investments = []
        for i, player in enumerate(players):
            investment = int(investment_patterns[i][round_num - 1])  # Round 1 = index 0
            investments.append(investment)
            player_points[i] += (10 - investment)
            print(f"{player} invests: {investment} units")
        
        investment_vectors.append(investments.copy())
        
        # Calculate system health change
        avg_investment = sum(investments) / len(investments)
        system_health += avg_investment
        system_health = min(system_health, max_health)
        system_health -= 5
        
        # Display round results
        print(f"\nInvestments: {investments}")
        print(f"Average investment: {avg_investment:.1f}\n")
        
        # Check if game ends
        if system_health <= 0:
            print("GAME OVER - System Health reached 0!")
            print("All players receive 0 points")
            return investment_vectors, [0, 0, 0], investment_patterns, game_id
    
    # Game completed successfully
    if system_health > 0:
        print("GAME COMPLETED SUCCESSFULLY!")
        print(f"Final System Health: {system_health:.1f}")
        print(f"Final points: {player_points}")
        return investment_vectors, player_points, investment_patterns, game_id
    else:
        return investment_vectors, [0, 0, 0], investment_patterns, game_id

if __name__ == "__main__":
    # Choose mode: 0 for original simulation, 1 for player choice mode
    mode = input("Choose mode - (1) Play as a player, (2) Watch simulation: ")
    
    if mode == "1":
        player_choice = int(input("Which player to impersonate? (0=Player A, 1=Player B, 2=Player C): "))
        vectors, final_points, patterns, game_id = simulate_with_player_choice(player_choice)
    else:
        vectors, final_points, patterns, game_id = simulate_investment_game()
    
    print(f"\nInvestment vectors by round: {vectors}")
    print(f"Final scores: {final_points}")
    print(f"\nOriginal investment patterns used (Game {game_id}):")
    for i, pattern in enumerate(patterns):
        print(f"Player {chr(65+i)}: {pattern}")
