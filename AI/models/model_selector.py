import os
import sys
import tensorflow as tf
import keras
import AI.models.MoE_1 as moe_1
import AI.models.MoE_2 as moe_2
import AI.models.transformer as transformer_model
import AI.models.resnet as resnet_model
import AI.training.scheduler as scheduler
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__name__), '..')))

custom_objects = {
    'WarmupCosineDecay': scheduler.WarmupCosineDecay,
    'MHA': moe_1.MHA,
    'FFN': moe_1.FFN,
    'DynamicAssembly': moe_1.DynamicAssembly,
    'TokenAndPositionEmbedding': transformer_model.TokenAndPositionEmbedding,
    'TransformerBlock': transformer_model.TransformerBlock,
}

def identify_architecture(model):
    """
    Identifies the model architecture based on its name or layers.
    """
    model_name = getattr(model, 'name', '').lower()
    if 'moe_2' in model_name:
        return 'm2'
    if 'moe_1' in model_name:
        return 'm1'

    layer_names = [l.name.lower() for l in model.layers]
    if any('win_out' in n for n in layer_names) or any('score_out' in n for n in layer_names):
        return 'm2'
    if any('dynamic_assembly' in n for n in layer_names):
        return 'm1'
    if any('conv2d' in n for n in layer_names):
        return 'resnet'
    
    return 'transformer'

def try_load_model(model_path, config=None):
    if config is None: config = {}
    
    if "Hybrid" in model_path:
        config['hybrid'] = True
        print(f" [Auto-Config] Detected Hybrid model from path: {model_path}")
    if "3G" in model_path or "TF3" in model_path or "4G" in model_path:
        config['embed_dim'] = 192 if "4G" in model_path else 256
        config['block'] = 6 if "4G" in model_path else 8
        config['head'] = 6 if "4G" in model_path else 8
        config['arch'] = 'transformer'
        print(f" [Auto-Config] Detected Heavy model from path: {model_path}")
    elif "MoE-1" in model_path or "M1" in model_path:
        config['embed_dim'] = 128
        config['block'] = 4
        config['head'] = 4
        config['arch'] = 'moe_1'
        print(f" [Auto-Config] Detected MoE-1 model from path: {model_path}")
    elif "MoE-2" in model_path or "M2" in model_path:
        config['embed_dim'] = 128
        config['block'] = 4
        config['head'] = 8
        config['arch'] = 'moe_2'
        print(f" [Auto-Config] Detected MoE-2 model from path: {model_path}")

    # Set up custom objects based on architecture hint
    arch_hint = config.get('arch', 'transformer').lower()
    load_custom_objects = custom_objects.copy()
    
    if arch_hint == 'moe_2':
        load_custom_objects['MHA'] = moe_2.MHA
        load_custom_objects['FFN'] = moe_2.FFN
        load_custom_objects['DynamicAssembly'] = moe_2.DynamicAssembly
        load_custom_objects['TokenAndPositionEmbedding'] = moe_2.TokenAndPositionEmbedding
        load_custom_objects['RMSNorm'] = moe_2.RMSNorm
        load_custom_objects['AttentionPooling'] = moe_2.AttentionPooling
    elif arch_hint == 'moe_1':
        load_custom_objects['MHA'] = moe_1.MHA
        load_custom_objects['FFN'] = moe_1.FFN
        load_custom_objects['DynamicAssembly'] = moe_1.DynamicAssembly
        load_custom_objects['TokenAndPositionEmbedding'] = moe_1.TokenAndPositionEmbedding

    try:
        with keras.utils.custom_object_scope(load_custom_objects):
            model = keras.models.load_model(model_path, compile=False)
            arch = identify_architecture(model)
            print(f"Successfully loaded model directly. Identified architecture: {arch.upper()} ({model_path})")

            # Check if steps overriding is needed for Zero-shot Depth Extrapolation
            if config and 'steps' in config:
                target_steps = config['steps']
                current_steps = None
                
                # DynamicAssembly レイヤーを探して現在の steps を取得
                for layer in model.layers:
                    if hasattr(layer, 'steps'):
                        current_steps = layer.steps
                        break
                    if hasattr(layer, 'layers'): # ネストされている場合
                        for sub_layer in layer.layers:
                            if hasattr(sub_layer, 'steps'):
                                current_steps = sub_layer.steps
                                break
                
                if current_steps is not None and current_steps != target_steps:
                    print(f" [Auto-Config] Model has steps={current_steps}, but config requires steps={target_steps}. Rebuilding model for Zero-shot Depth Extrapolation...")
                    new_model = create_model(config)
                    input_shape = new_model.inputs[0].shape
                    planes = input_shape[-1] if input_shape[-1] is not None else 3
                    dummy_board = tf.zeros((1, 8, 8, planes))
                    new_model(dummy_board, training=False)
                    new_model.set_weights(model.get_weights())
                    model = new_model
                    print(f"Successfully rebuilt model with steps={target_steps}.")

            return model
    except Exception as e:
        print(f"Direct load failed: {e}")
        pass

    if config:
        try:
            print(f"Building model from config for {model_path}")
            model = create_model(config)
            _build_and_load_weights(model, model_path)
            return model
        except Exception as e:
            raise ValueError(f"Failed to build/load model from config: {e}")

    raise ValueError(f"Could not load model {model_path}. Direct load failed and no config provided.")

def _build_and_load_weights(model, weights_path):
    if not os.path.exists(weights_path):
        print(f"No weight file found at {weights_path}. Starting with fresh weights.")
        return

    dummy_board = tf.zeros((1, 8, 8, 2))
    try:
        model(dummy_board)
    except Exception:
        pass
        
    try:
        model.load_weights(weights_path, skip_mismatch=True)
        print(f"Weights restored from {weights_path}")
    except Exception as e:
        print(f"Failed to load weights from {weights_path}: {e}")
        raise e

def create_model(config):
    arch = config.get('arch', 'transformer').lower()
    if arch == 'moe_2':
        return moe_2.build_model(config)
    elif arch == 'moe_1':
        return moe_1.build_model(config)
    elif arch == 'resnet':
        return resnet_model.build_model(config)
    else:
        return transformer_model.build_model(
            d_model=config.get('embed_dim', 128), 
            num_blocks=config.get('block', 4), 
            num_heads=config.get('head', 4)
        )
