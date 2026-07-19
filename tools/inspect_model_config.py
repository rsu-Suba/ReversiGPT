import os
import sys
import keras
import tensorflow as tf

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from AI.models.model_selector import custom_objects

MODEL_PATH = 'models/TF/TD-2.keras'

def inspect():
    try:
        model = keras.models.load_model(MODEL_PATH, custom_objects=custom_objects, compile=False)
        print("Model loaded successfully.")
        print(f"Inputs: {len(model.inputs)}")
        print(f"Outputs: {len(model.outputs)}")
        print(f"Output Names: {model.output_names}")
        
        for layer in model.layers:
            if 'transformer_block' in layer.name:
                cfg = layer.get_config()
                print(f"TransformerBlock Config: {cfg}")
                break
                
    except Exception as e:
        print(f"Error loading model: {e}")

if __name__ == "__main__":
    inspect()
