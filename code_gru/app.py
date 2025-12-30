# import streamlit as st
# import os
# import json
# import re
# import cv2
# import numpy as np
# from streamlit_mic_recorder import mic_recorder

# # Project modules
# import audio_processor
# import translator
# import data_utils
# import renderer
# from config import *
# from gru_utils import GRUTransitionManager

# # Page Setup
# st.set_page_config(page_title="Sound2Sign", page_icon="🤟", layout="centered")

# st.title("🤟 Sound2Sign: ISL Interpreter")
# st.markdown("Convert English speech or text into **Indian Sign Language (ISL)** animations.")

# # 1. SIDEBAR CONFIGURATION
# with st.sidebar:
#     st.header("Settings")
#     speed = st.radio("Playback Speed", ["Normal (60 FPS)", "Slow (30 FPS)"], index=0)
#     playback_fps = 30 if "Slow" in speed else 60
    
#     st.info("This app uses Mistral (via Ollama) for linguistic translation.")
    
#     # Initialize GRU Manager once
#     model_path = os.path.join(BASE_PATH, 'models_gru', 'hand_bridge_gru-f8.h5')
#     if os.path.exists(model_path):
#         gru_manager = GRUTransitionManager(model_path)
#         st.success("GRU Model Loaded")
#     else:
#         gru_manager = None
#         st.error(f"GRU Model not found at: {model_path}")

# # 2. INPUT SELECTION
# tab1, tab2 = st.tabs(["💬 Text Input", "🎙️ Voice Input"])

# eng_input = ""

# with tab1:
#     eng_input = st.text_input("Enter English sentence:", placeholder="Type here...")

# with tab2:
#     st.write("Click to record your voice:")
#     audio_data = mic_recorder(
#         start_prompt="⏺️ Start Recording",
#         stop_prompt="⏹️ Stop Recording",
#         key='recorder'
#     )
    
#     if audio_data:
#         temp_path = "temp_web_audio.wav"
#         with open(temp_path, "wb") as f:
#             f.write(audio_data['bytes'])
        
#         with st.spinner("Transcribing audio..."):
#             eng_input = audio_processor.transcriber.transcribe_audio_file(temp_path)
#             st.success(f"Recognized: {eng_input}")
        
#         if os.path.exists(temp_path):
#             os.remove(temp_path)

# # 3. PROCESSING PIPELINE
# if st.button("Generate Sign Language Video") and eng_input:
#     if gru_manager is None:
#         st.error("Cannot proceed: GRU model is missing.")
#         st.stop()

#     with st.status("Processing Pipeline...", expanded=True) as status:
#         # Step 1: Translation
#         st.write("Translating English to ISL Gloss...")
#         gloss_str, exp_str = translator.get_isl_from_ollama(eng_input)
#         st.code(f"Gloss: {gloss_str}\nExpressions: {exp_str}")

#         # Step 2: Data Loading & Mapping
#         st.write("Fetching sign coordinates...")
#         if not os.path.exists(JSON_PATH):
#             st.error(f"Mapping file not found at {JSON_PATH}")
#             st.stop()

#         with open(JSON_PATH) as f:
#             raw_map = json.load(f)
#             gloss_map = {k.upper(): v for k, v in raw_map.items()}
        
#         raw_words = re.sub(r'[^\w\s]', '', gloss_str).split()
#         raw_exps = exp_str.split()
        
#         final_words, final_exps = [], []
#         for i in range(len(raw_words)):
#             word, expr = raw_words[i].upper(), raw_exps[i].lower()
#             if word in gloss_map:
#                 final_words.append(word)
#                 final_exps.append(expr)
#             else:
#                 st.warning(f"Word '{word}' missing from dataset.")

#         if not final_words:
#             st.error("No matching signs found in dataset.")
#             st.stop()

#         # Step 3: Synthesis with GRU Transitions
#         st.write("Synthesizing body and face frames with GRU...")
#         full_body, full_face = [], []
        
#         for w, ex in zip(final_words, final_exps):
#             body_data = None
#             video_filename = np.random.choice(gloss_map[w]) 
#             video_id = os.path.splitext(video_filename)[0] 
#             expected_npy_name = f"{video_id}_{w.lower()}.npy"
            
#             for f_name in os.listdir(FEATURES_DIR):
#                 if f_name.lower() == expected_npy_name.lower():
#                     body_data = np.load(os.path.join(FEATURES_DIR, f_name))
#                     break
            
#             if body_data is None: 
#                 continue 

#             face_src = data_utils.get_face_npy(ex)

#             if full_body:
#                 # --- GRU TRANSITION LOGIC ---
#                 # Take last 5 frames of previous sign for temporal context
#                 context_frames = full_body[-1][-5:]
#                 target_first_frame = body_data[0]
                
#                 # Generate transition (default length 12 frames)
#                 b_br = gru_manager.generate_bridge(context_frames, target_first_frame, bridge_length=12)
#                 full_body.append(b_br)
                
#                 # Align Face Bridge length to Body Bridge length
#                 f_a, f_b = full_face[-1][-1], face_src[0]
#                 f_bridge = [(1-t/(len(b_br)-1))*f_a + (t/(len(b_br)-1))*f_b for t in range(len(b_br))]
#                 full_face.append(np.array(f_bridge))

#             full_body.append(body_data)
#             full_face.append(data_utils.sync_face_to_duration(face_src, len(body_data)))

#         # Step 4: Video Generation
#         st.write("Rendering final video...")
#         final_b, final_f = np.concatenate(full_body), np.concatenate(full_face)
        
#         # Ensure output directory exists
#         os.makedirs(os.path.dirname(OUTPUT_VIDEO_PATH), exist_ok=True)
        
#         vw = cv2.VideoWriter(OUTPUT_VIDEO_PATH, cv2.VideoWriter_fourcc(*'mp4v'), playback_fps, (W, H))
        
#         ref_b = final_b[0]
#         for i in range(len(final_b)):
#             frame = renderer.draw_frame(final_b[i], final_f[i], ref_b)
#             vw.write(frame)
#         vw.release()
        
#         status.update(label="Rendering Complete!", state="complete", expanded=False)

#     # 4. DISPLAY RESULTS
#     st.divider()
#     st.subheader("Final Output")
    
#     if os.path.exists(OUTPUT_VIDEO_PATH):
#         # NOTE: mp4v codec may not play in all browsers. 
#         # If video doesn't show, consider re-encoding with ffmpeg to H.264 (avc1)
#         video_file = open(OUTPUT_VIDEO_PATH, 'rb')
#         video_bytes = video_file.read()
#         st.video(video_bytes)
        
#         st.download_button(
#             label="⬇️ Download Video",
#             data=video_bytes,
#             file_name="isl_sign_output.mp4",
#             mime="video/mp4"
#         )









import streamlit as st
import os
import json
import re
import cv2
import numpy as np
from streamlit_mic_recorder import mic_recorder

# Project modules
import audio_processor
import translator
import data_utils
import renderer
from config import *
from gru_utils import GRUTransitionManager

# Page Setup
st.set_page_config(page_title="Sound2Sign", page_icon="🤟", layout="centered")

st.title("🤟 Sound2Sign: ISL Interpreter")
st.markdown("Convert English speech or text into **Indian Sign Language (ISL)** animations.")

# 1. SIDEBAR CONFIGURATION
with st.sidebar:
    st.header("Settings")
    speed = st.radio("Playback Speed", ["Normal (60 FPS)", "Slow (30 FPS)"], index=0)
    playback_fps = 30 if "Slow" in speed else 60
    
    st.info("This app uses Mistral (via Ollama) for linguistic translation.")
    
    # Initialize GRU Manager once
    model_path = os.path.join(BASE_PATH, 'models_gru', 'hand_bridge_gru-f8.h5')
    if os.path.exists(model_path):
        gru_manager = GRUTransitionManager(model_path)
        st.success("✅ GRU Model Loaded")
    else:
        gru_manager = None
        st.error(f"❌ GRU Model not found at: {model_path}")

# 2. INPUT SELECTION
tab1, tab2 = st.tabs(["💬 Text Input", "🎙️ Voice Input"])

eng_input = ""
with tab1:
    eng_input = st.text_input("Enter English sentence:", placeholder="Type here...")

with tab2:
    st.write("Click to record your voice:")
    audio_data = mic_recorder(start_prompt="⏺️ Start Recording", stop_prompt="⏹️ Stop Recording", key='recorder')
    
    if audio_data:
        temp_path = "temp_web_audio.wav"
        with open(temp_path, "wb") as f:
            f.write(audio_data['bytes'])
        with st.spinner("Transcribing audio..."):
            eng_input = audio_processor.transcriber.transcribe_audio_file(temp_path)
            st.success(f"Recognized: {eng_input}")
        if os.path.exists(temp_path):
            os.remove(temp_path)

# 3. PROCESSING PIPELINE
if st.button("Generate Sign Language Video") and eng_input:
    if gru_manager is None:
        st.error("Cannot proceed: GRU model is missing.")
        st.stop()

    with st.status("Processing Pipeline...", expanded=True) as status:
        # Step 1: Translation
        st.write("Translating English to ISL Gloss...")
        gloss_str, exp_str = translator.get_isl_from_ollama(eng_input)
        st.code(f"Gloss: {gloss_str}\nExpressions: {exp_str}")

        # Step 2: Data Loading
        st.write("Fetching sign coordinates...")
        with open(JSON_PATH) as f:
            raw_map = json.load(f)
            gloss_map = {k.upper(): v for k, v in raw_map.items()}
        
        raw_words = re.sub(r'[^\w\s]', '', gloss_str).split()
        raw_exps = exp_str.split()
        
        final_words, final_exps = [], []
        for i in range(len(raw_words)):
            word, expr = raw_words[i].upper(), raw_exps[i].lower()
            if word in gloss_map:
                final_words.append(word)
                final_exps.append(expr)
            else:
                st.warning(f"Word '{word}' missing from dataset.")

        if not final_words:
            st.error("No matching signs found in dataset.")
            st.stop()

        # Step 3: Hybrid Synthesis (GRU Hands + Cosine Body)
        st.write("Synthesizing frames (GRU Hands + Cosine Body)...")
        full_body, full_face = [], []
        
        for w, ex in zip(final_words, final_exps):
            body_data = None
            video_filename = np.random.choice(gloss_map[w]) 
            video_id = os.path.splitext(video_filename)[0] 
            expected_npy_name = f"{video_id}_{w.lower()}.npy"
            
            for f_name in os.listdir(FEATURES_DIR):
                if f_name.lower() == expected_npy_name.lower():
                    body_data = np.load(os.path.join(FEATURES_DIR, f_name))
                    break
            
            if body_data is None: continue 
            face_src = data_utils.get_face_npy(ex)

            if full_body:
                # --- HYBRID TRANSITION LOGIC ---
                # 1. Body Bridge (Cosine Interpolation for shoulders/torso)
                b_br_cosine = data_utils.bridge(full_body[-1][-1], body_data[0])
                
                # 2. Hand Bridge (GRU Prediction for fluid hand paths)
                # Increased context to 10 frames for better momentum recognition
                context_frames = full_body[-1][-10:] 
                target_first_frame = body_data[0]
                
                # Generate GRU hands matching the length of the cosine bridge
                bridge_len = len(b_br_cosine)
                b_br_gru_hands = gru_manager.generate_bridge(context_frames, target_first_frame, bridge_length=bridge_len)
                
                # 3. Merge: Use Cosine for Body, GRU for Hands
                final_bridge = b_br_cosine.copy()
                final_bridge[:, 132:258] = b_br_gru_hands[:, 132:258]
                full_body.append(final_bridge)
                
                # 4. Face Bridge (Linear align to bridge length)
                f_a, f_b = full_face[-1][-1], face_src[0]
                f_bridge = [(1-t/(bridge_len-1))*f_a + (t/(bridge_len-1))*f_b for t in range(bridge_len)]
                full_face.append(np.array(f_bridge))

            full_body.append(body_data)
            full_face.append(data_utils.sync_face_to_duration(face_src, len(body_data)))

        # # --- Step 3: Synthesis with Boundary Logic ---
        # st.write("Synthesizing frames with Mid-Air Idle Boundary...")
        # full_body, full_face = [], []

        # for idx, (w, ex) in enumerate(zip(final_words, final_exps)):
        #     is_last = (idx == len(final_words) - 1)
        #     body_data = None
            
        #     # ... (Loading body_data logic remains same as before) ...
        #     video_filename = np.random.choice(gloss_map[w]) 
        #     video_id = os.path.splitext(video_filename)[0] 
        #     expected_npy_name = f"{video_id}_{w.lower()}.npy"
        #     for f_name in os.listdir(FEATURES_DIR):
        #         if f_name.lower() == expected_npy_name.lower():
        #             body_data = np.load(os.path.join(FEATURES_DIR, f_name))
        #             break
            
        #     if body_data is None: continue 
            
        #     # APPLY BOUNDARY: Only allow the last sign to drop below the line
        #     body_data = data_utils.apply_boundary_constraint(body_data, is_last_sign=is_last)
        #     face_src = data_utils.get_face_npy(ex)

        #     if full_body:
        #         # --- HYBRID TRANSITION LOGIC ---
        #         # 1. Body Bridge (Cosine Interpolation)
        #         b_br_cosine = data_utils.bridge(full_body[-1][-1], body_data[0])
        #         bridge_len = len(b_br_cosine)
                
        #         # 2. Hand Bridge (GRU Prediction with 15 frames context)
        #         # Context increased to 15 frames to capture better momentum
        #         context_frames = full_body[-1][-15:] 
        #         target_first_frame = body_data[0]
                
        #         b_br_gru_hands = gru_manager.generate_bridge(
        #             context_frames, 
        #             target_first_frame, 
        #             bridge_length=bridge_len
        #         )
                
        #         # 3. Merge: Body (Cosine) + Hands (GRU)
        #         final_bridge = b_br_cosine.copy()
        #         final_bridge[:, 132:258] = b_br_gru_hands[:, 132:258]
        #         full_body.append(final_bridge)
                
        #         # 4. Face Bridge (Linear)
        #         f_a, f_b = full_face[-1][-1], face_src[0]
        #         f_bridge = [(1-t/(bridge_len-1))*f_a + (t/(bridge_len-1))*f_b for t in range(bridge_len)]
        #         full_face.append(np.array(f_bridge))

        #     full_body.append(body_data)
        #     full_face.append(data_utils.sync_face_to_duration(face_src, len(body_data)))

        # Step 4: Video Generation
        st.write("Rendering final video...")
        final_b, final_f = np.concatenate(full_body), np.concatenate(full_face)
        os.makedirs(os.path.dirname(OUTPUT_VIDEO_PATH), exist_ok=True)
        vw = cv2.VideoWriter(OUTPUT_VIDEO_PATH, cv2.VideoWriter_fourcc(*'mp4v'), playback_fps, (W, H))
        
        ref_b = final_b[0]
        for i in range(len(final_b)):
            frame = renderer.draw_frame(final_b[i], final_f[i], ref_b)
            vw.write(frame)
        vw.release()
        status.update(label="Rendering Complete!", state="complete", expanded=False)

    # 4. DISPLAY RESULTS
    st.divider()
    st.subheader("Final Output")
    if os.path.exists(OUTPUT_VIDEO_PATH):
        video_bytes = open(OUTPUT_VIDEO_PATH, 'rb').read()
        st.video(video_bytes)
        st.download_button(label="⬇️ Download Video", data=video_bytes, file_name="isl_sign_output.mp4", mime="video/mp4")