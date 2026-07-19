import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from tools.compare_models import run_comparison_fast

def main():
    m1_2_path = "./models/TF/M1_2.keras"
    m1_2_name = "M1_2"
    
    m1_path = "./models/TF/M1.h5"
    m1_name = "M1"
    
    random_path = "random"
    random_name = "Random"
    
    sims_list = [256, 512]
    puct_list = [1.41, 1.73, 2.0, 2.3, 2.5]
    
    games = 20
    workers = 20
    
    print(" Starting Grid Search for Best Parameters ")
    
    results = []
    
    for sims in sims_list:
        for puct in puct_list:
            print(f"--- Testing M1_2 with Sims: {sims}, PUCT: {puct} ")
            
            # 1. VS M1
            print(f"\n[1] vs M1 (Sims: 512, PUCT: 2.3)")
            stats_m1 = run_comparison_fast(
                m1_2_path, m1_2_name,
                m1_path, m1_name,
                num_games=games,
                sims_1=sims, sims_2=512,
                puct_1=puct, puct_2=2.3,
                workers=workers
            )
            m1_2_wins_vs_m1 = stats_m1[m1_2_name]["wins"]
            m1_2_stones_vs_m1 = stats_m1[m1_2_name]["stones"]
            
            print(f"\n[2] vs Random")
            stats_rand = run_comparison_fast(
                m1_2_path, m1_2_name,
                random_path, random_name,
                num_games=games,
                sims_1=sims, sims_2=1,
                puct_1=puct, puct_2=0.0,
                workers=workers
            )
            m1_2_wins_vs_rand = stats_rand[m1_2_name]["wins"]
            m1_2_stones_vs_rand = stats_rand[m1_2_name]["stones"]
            
            results.append({
                "sims": sims,
                "puct": puct,
                "wins_vs_m1": m1_2_wins_vs_m1,
                "stones_vs_m1": m1_2_stones_vs_m1,
                "stones_vs_rand": m1_2_stones_vs_rand
            })
            
    print("--- Sims | PUCT | Wins vs M1 | Stones vs M1 | Stones vs Random")
    for res in results:
        print(f"{res['sims']:<4} | {res['puct']:<4.2f} | {res['wins_vs_m1']:<10} | {res['stones_vs_m1']:<12.1f} | {res['stones_vs_rand']:.1f}")

if __name__ == "__main__":
    main()
