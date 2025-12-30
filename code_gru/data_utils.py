import os
import random
import numpy as np
from config import FEATURES_DIR, FACE_NPY_DIR, F_TRANSITION_LEN


# # Add this function to data_utils.py
# from config import IDLE_BOUNDARY_Y, WRIST_L_Y, WRIST_R_Y, ELBOW_L_Y, ELBOW_R_Y

# def apply_boundary_constraint(frames, is_last_sign=False):
#     """
#     Prevents wrists from dropping below the IDLE_BOUNDARY_Y.
#     If is_last_sign is True, we allow the natural drop at the very end.
#     """
#     if is_last_sign:
#         return frames  # Allow full motion for the final word

#     clamped_frames = frames.copy()
#     for i in range(len(clamped_frames)):
#         # Clamp Left Wrist Y
#         if clamped_frames[i, WRIST_L_Y] > IDLE_BOUNDARY_Y:
#             clamped_frames[i, WRIST_L_Y] = IDLE_BOUNDARY_Y
        
#         # Clamp Right Wrist Y
#         if clamped_frames[i, WRIST_R_Y] > IDLE_BOUNDARY_Y:
#             clamped_frames[i, WRIST_R_Y] = IDLE_BOUNDARY_Y
            
#         # Optional: Clamp all Hand Landmarks (indices 132 to 258)
#         # Your hands are 21 points each. Every 3rd value (y) starting from index 133, 136...
#         for h_idx in range(133, 258, 3):
#              if clamped_frames[i, h_idx] > IDLE_BOUNDARY_Y:
#                  clamped_frames[i, h_idx] = IDLE_BOUNDARY_Y
                 
#     return clamped_frames


# # Add to data_utils.py
# def trim_sign_to_boundary(frames, boundary_y, is_last=False, is_first=False):
#     """
#     Removes frames from the start and end of a sign where hands are below boundary.
#     """
#     start_idx = 0
#     end_idx = len(frames)

#     # If not the first sign, trim the 'rising' motion
#     if not is_first:
#         for i in range(len(frames)):
#             if frames[i, WRIST_L_Y] < boundary_y or frames[i, WRIST_R_Y] < boundary_y:
#                 start_idx = i
#                 break
    
#     # If not the last sign, trim the 'dropping' motion
#     if not is_last:
#         for i in range(len(frames) - 1, -1, -1):
#             if frames[i, WRIST_L_Y] < boundary_y or frames[i, WRIST_R_Y] < boundary_y:
#                 end_idx = i
#                 break
                
#     return frames[start_idx:end_idx]

def bridge(a, b):
    d = np.linalg.norm(a[195:197] - b[195:197])
    n = int(np.clip(d * 35, 8, 20))
    out = [((1-(0.5-0.5*np.cos(np.pi*(i/(n-1)))))*a + (0.5-0.5*np.cos(np.pi*(i/(n-1))))*b) for i in range(n)]
    return np.array(out)

def get_face_npy(expression):
    """
    Tries to load requested expression. 
    If missing, defaults to 'static'.
    If 'static' is missing, returns zeroed array.
    """
    expr_clean = expression.strip().lower()
    folder_path = os.path.join(FACE_NPY_DIR, expr_clean)
    
    # 1. Try to find the requested expression
    if os.path.exists(folder_path):
        files = [f for f in os.listdir(folder_path) if f.endswith('.npy')]
        if files: 
            return np.load(os.path.join(folder_path, random.choice(files)))
    
    # 2. Fallback to 'static' if expression not found
    if expr_clean != 'static':
        print(f"--- Notice: '{expr_clean}' not found, falling back to 'static' ---")
        return get_face_npy('static')
    
    # 3. Absolute Fallback (if even static folder is empty/missing)
    print("--- Warning: No facial data found at all. Using dummy zeros. ---")
    return np.zeros((30, 478, 3)) 

def sync_face_to_duration(face_data, target_len):
    # Standard synchronization logic from original code
    out = []
    while len(out) < target_len:
        to_add = min(len(face_data), target_len - len(out))
        out.extend(face_data[:to_add])
        if len(out) < target_len:
            a, b = face_data[-1], face_data[0]
            for t in range(min(F_TRANSITION_LEN, target_len - len(out))):
                out.append((1-(t/F_TRANSITION_LEN))*a + (t/F_TRANSITION_LEN)*b)
    return np.array(out[:target_len])