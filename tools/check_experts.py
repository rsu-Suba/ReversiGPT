import sys
import os
import numpy as np
import tensorflow as tf
from keras import models, mixed_precision

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from AI.models.model_selector import try_load_model, identify_architecture
from AI.config_loader import load_config

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

try:
    mixed_precision.set_global_policy('mixed_float16')
except:
    pass

def analyze_experts(model_path):
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return

    print(f"Loading model: {model_path}")
    
    if "moe-5" in model_path.lower():
        config = load_config(type('Args', (), {'model': 'moe-5'}))
    elif "moe-4" in model_path.lower():
        config = load_config(type('Args', (), {'model': 'moe-4'}))
    elif "moe-3" in model_path.lower():
        config = load_config(type('Args', (), {'model': 'moe-3'}))
    elif "moe-1" in model_path.lower() or "m1" in model_path.lower():
        config = load_config(type('Args', (), {'model': 'm1'}))
    else:
        config = load_config(type('Args', (), {'model': 'm2'}))

    model = try_load_model(model_path, config=config)
    arch_type_id = identify_architecture(model)
    
    print(f"Detected Architecture ID: {arch_type_id.upper()}")
    
    moe_layers_info = []

    def find_moe_layers(current_model, prefix=""):
        if hasattr(current_model, 'layers'):
            for layer in current_model.layers:
                if hasattr(layer, 'layers'):
                    find_moe_layers(layer, prefix + layer.name + " > ")
                
                class_name = layer.__class__.__name__
                if "DynamicAssembly" in class_name or "Router" in class_name:
                    moe_layers_info.append((prefix + layer.name, layer))
        elif hasattr(current_model, 'submodules'):
            for sm in current_model.submodules:
                find_moe_layers(sm, prefix)

    find_moe_layers(model)
    print(f"Found {len(moe_layers_info)} MoE blocks.")

    if not moe_layers_info:
        print("Error: No MoE layers found. Checking all layers for 'last_probs' property...")
        for layer in model.layers:
            if hasattr(layer, 'last_probs'):
                moe_layers_info.append((layer.name, layer))
        
        if not moe_layers_info:
            return

    def create_board(desc, stones):
        b = np.zeros((8, 8), dtype=np.float32)
        for r, c, w in stones:
            if w == 1: b[r, c] = 1 
            elif w == 2: b[r, c] = 2 
        me = (b == 1).astype(np.float32)
        opp = (b == 2).astype(np.float32)
        return np.stack([me, opp], axis=-1)

    patterns = [
        ("Initial State", [
            (3,3,2), (3,4,1), (4,3,1), (4,4,2)
        ]),
        ("Corner Capture (Me)", [
            (0,0,1), (0,1,2), (1,0,2), (1,1,2), (3,3,2), (3,4,1), (4,3,1), (4,4,2)
        ]),
        ("Edge Stability", [
            (0,2,1), (0,3,1), (0,4,1), (3,3,2), (3,4,1), (4,3,1), (4,4,2)
        ]),
        ("Late Game / Full Board", [
            (r,c, 1 if (r+c)%2==0 else 2) for r in range(8) for c in range(8) if not (r==0 and c==0)
        ])
    ]

    print("\n" + "="*50)
    print(" MOE EXPERT ROUTING ANALYSIS")
    print("="*50)
    
    for name, stones in patterns:
        print(f"\n[Scenario] {name}")
        board_input = tf.convert_to_tensor(np.expand_dims(create_board(name, stones), axis=0))
        
        _ = model(board_input, training=False)
        
        for layer_name, layer in moe_layers_info:
            print(f"  Layer: {layer_name}")
            if hasattr(layer, 'last_probs') and layer.last_probs is not None:
                probs = layer.last_probs
                if hasattr(probs, 'numpy'):
                    p_val = probs.numpy()[0]
                else:
                    p_val = np.array(probs[0])
                
                if len(p_val.shape) == 2:
                    p_avg = np.mean(p_val, axis=0)
                else:
                    p_avg = p_val
                
                p_str = " | ".join([f"E{i}: {val*100:5.1f}%" for i, val in enumerate(p_avg)])
                
                sorted_indices = np.argsort(p_avg)[::-1]
                top_str = "Top Weights: "
                for rank, idx in enumerate(sorted_indices):
                    if p_avg[idx] < 0.01: break
                    top_str += f"#{rank+1}(E{idx})={p_avg[idx]*100:.1f}% "
                
                best = np.argmax(p_avg)
                
                bar = ""
                for val in p_avg:
                    bar += "█" * int(val * 10) + "░" * (10 - int(val * 10)) + " "
                
                print(f"    {bar}")
                print(f"    Usage: {p_str}")
                print(f"    {top_str}")
                
                if len(p_val.shape) == 2 and p_val.shape[0] == 64:
                    print(f"    [Spatial Heatmaps for Active Experts]")
                    for e in range(p_val.shape[1]):
                        if p_avg[e] > 0.05:
                            print(f"      Expert {e} (Avg: {p_avg[e]*100:.1f}%):")
                            heatmap = p_val[:, e].reshape(8, 8)
                            for r in range(8):
                                row_str = "        "
                                for c in range(8):
                                    v = heatmap[r, c]
                                    if v >= 0.7: row_str += "██ "
                                    elif v >= 0.4: row_str += "▓▓ "
                                    elif v >= 0.1: row_str += "▒▒ "
                                    else: row_str += "·· "
                                print(row_str)
            else:
                print("    Status: No routing data available.")

if __name__ == "__main__":
    target_model = "./models/TF/MoE-3.keras"
    if len(sys.argv) > 1:
        target_model = sys.argv[1]
    
    if not os.path.exists(target_model) and target_model == "./models/TF/MoE-3.keras":
        target_model = "./models/TF/MoE-2.keras"

    analyze_experts(target_model)
