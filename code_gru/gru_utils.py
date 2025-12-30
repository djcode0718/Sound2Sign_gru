# # import numpy as np
# # import tensorflow as tf
# # from tensorflow.keras.models import load_model
# # import os

# # class GRUTransitionManager:
# #     def __init__(self, model_path):
# #         """Initializes and loads the trained GRU model."""
# #         if not os.path.exists(model_path):
# #             print(f"ERROR: Model not found at {model_path}")
# #             self.model = None
# #         else:
# #             self.model = load_model(model_path)
        
# #         self.max_len = 150
# #         self.feature_size = 258

# #     def generate_bridge(self, start_sequence, target_frame, bridge_length=12):
# #         """
# #         Uses the GRU to predict smooth transition frames.
# #         - start_sequence: Last few frames of previous Sign (shape: [N, 258])
# #         - target_frame: First frame of next Sign (shape: [258,])
# #         """
# #         if self.model is None:
# #             # Fallback to simple interpolation if model is missing
# #             return np.array([((1-t/bridge_length)*start_sequence[-1] + (t/bridge_length)*target_frame) 
# #                              for t in range(bridge_length)])

# #         current_seq = list(start_sequence)
# #         predicted_bridge = []

# #         for i in range(bridge_length):
# #             # 1. Prepare input sequence (pad/slice to match MAX_LEN)
# #             input_data = np.array(current_seq)
# #             if len(input_data) > self.max_len:
# #                 input_data = input_data[-self.max_len:]
            
# #             pad_width = ((0, self.max_len - len(input_data)), (0, 0))
# #             padded_input = np.pad(input_data, pad_width, mode='constant').reshape(1, self.max_len, self.feature_size)

# #             # 2. Predict next frame
# #             prediction = self.model.predict(padded_input, verbose=0)
# #             # Use the prediction corresponding to the last real timestep
# #             next_frame_pred = prediction[0, len(current_seq)-1, :]
            
# #             # 3. Blending: Gradually shift from GRU prediction to the exact target coordinate
# #             alpha = (i + 1) / bridge_length
# #             final_frame = (1 - alpha) * next_frame_pred + (alpha * target_frame)
            
# #             predicted_bridge.append(final_frame)
# #             current_seq.append(final_frame)

# #         return np.array(predicted_bridge)






import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
import os

class GRUTransitionManager:
    def __init__(self, model_path):
        """Initializes the GRU model for hand transition generation."""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"GRU Model not found at {model_path}")
        
        # Load model with custom objects if necessary
        self.model = load_model(
            model_path,
            custom_objects={'mse': tf.keras.losses.mse}
        )
        self.max_len = 100 # Match MAX_LEN from training
        self.feature_size = 126 # 63 per hand * 2

    def generate_bridge(self, context_frames, target_first_frame, bridge_length=12):
        """
        Generates transition frames between two signs.
        context_frames: The last few frames of the PREVIOUS sign (Frames, 258)
        target_first_frame: The first frame of the NEXT sign (258,)
        """
        # Extract hand landmarks (Indices 132 to 258)
        hand_context = context_frames[:, 132:258]
        hand_target = target_first_frame[132:258]
        
        generated_hands = []
        current_hand_context = hand_context.copy()

        for i in range(bridge_length):
            # Prepare input shape (1, 100, 126)
            inp = np.zeros((1, self.max_len, self.feature_size))
            # Use up to the last 100 frames as context
            slice_idx = min(len(current_hand_context), self.max_len)
            inp[0, :slice_idx, :] = current_hand_context[-slice_idx:]

            # Predict next frame
            pred = self.model.predict(inp, verbose=0)
            next_frame_pred = pred[0, slice_idx-1, :]

            # Linear Blending to ensure it hits the target hand position exactly
            alpha = (i + 1) / bridge_length
            blended_frame = (1 - alpha) * next_frame_pred + (alpha * hand_target)

            generated_hands.append(blended_frame)
            current_hand_context = np.vstack([current_hand_context, blended_frame])

        # Reconstruct full frames (Body/Face from context, Hands from GRU)
        bridge_full = []
        last_full_frame = context_frames[-1].copy()
        
        for h_frame in generated_hands:
            new_frame = last_full_frame.copy()
            new_frame[132:258] = h_frame
            bridge_full.append(new_frame)

        return np.array(bridge_full)