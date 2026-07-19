import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from tools.compare_models import run_comparison

def main():
    m1_path = "./models/TF/MoE-5.keras"
    m1_name = "MoE-5"
    
    opponents = [
        ("./models/TF/3G.h5", "TF-3G"),
        ("./models/TF/MoE-1.h5", "MoE-1"),
        ("./models/TF/MoE-4.keras", "MoE-4")
    ]
    
    games = 20
    sims = 20
    
    print("Starting Tournament...")
    for opp_path, opp_name in opponents:
        print(f" Ultimate Matchup: {m1_name} vs {opp_name} ")
        stats = run_comparison(m1_path, m1_name, opp_path, opp_name, games, sims, game_verbose=False, black_thinks_like_white=False)
        print(f"Final Stats against {opp_name}: {stats}\n")

if __name__ == "__main__":
    main()
