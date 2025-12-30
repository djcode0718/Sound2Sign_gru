import os
import mediapipe as mp

# ===================== PATH CONFIGURATION =====================
BASE_PATH = r"/Users/sj/Documents/sound2sign_gru"
FEATURES_DIR = os.path.join(BASE_PATH, 'processed_npy_flattened_gru')
JSON_PATH = os.path.join(BASE_PATH, 'gloss_mapping_f8_gru.json')
FACE_NPY_DIR = os.path.join(BASE_PATH, 'facial_data_npy_full_gru')
OLLAMA_URL = "http://localhost:11434/api/generate"
OUTPUT_VIDEO_PATH = os.path.join(BASE_PATH, 'output_videos_gru/FINAL_SIGN_VIDEO_gru_1.mp4')

# ===================== RENDERING CONSTANTS =====================
W, H = 800, 800
SCALE = 350
FACE_SCALE_MULT = 1.5 
OFFSET_X, OFFSET_Y = 400, 400
CAMERA_Y_SHIFT, NECK_OFFSET = -0.25, 0.45
F_TRANSITION_LEN = 8

STATIC_BODY = {11: (-0.45, 0.0), 12: (0.45, 0.0), 23: (-0.35, 2.038), 24: (0.35, 2.038)}
HAND_CONNECTIONS = mp.solutions.holistic.HAND_CONNECTIONS
FACEMESH_CONNS = mp.solutions.face_mesh_connections

# Add this to your existing config.py
# 0.55 is roughly mid-chest/stomach level. 
# Lower values (e.g., 0.4) are higher up on the screen.
# IDLE_BOUNDARY_Y = 0.55 

# # Landmark Indices for Flattened Array (258 features)
# WRIST_L_Y = 61
# WRIST_R_Y = 65
# ELBOW_L_Y = 53
# ELBOW_R_Y = 57

# # Hand Landmarks range from 132 to 258