Sound2Sign: Indian Sign Language (ISL) Interpreter
Sound2Sign is a deep learning-powered system designed to bridge the communication gap by translating English speech or text into fluid Indian Sign Language (ISL) animations. By combining Faster-Whisper for transcription, Mistral AI for linguistic translation, and a hybrid GRU-Cosine motion synthesis engine, the project generates realistic skeletal animations that avoid the "robotic" resets typical of standard sign language synthesis.

🚀 Key Features
Multi-Modal Input: Supports real-time voice recording via Faster-Whisper and direct text input.

Linguistic Translation: Uses a rule-based deterministic engine powered by Mistral (Ollama) to convert English to ISL Gloss and facial expressions.

Hybrid Motion Synthesis:

GRU Model: Predicts complex, non-linear hand transitions for a fluid signing flow.

Cosine Interpolation: Provides "slow-in, slow-out" physics-based transitions for the body skeleton.

Intelligent Continuity: Implements a "Mid-Air Idle" boundary that prevents hands from dropping to the bottom between signs, ensuring a continuous motion path.

Web Interface: A clean, interactive Streamlit dashboard for generation and video playback.

🛠️ Tech Stack
Language: Python 3.10

Deep Learning: TensorFlow 2.15+, Keras

Computer Vision: MediaPipe (Holistic/Pose), OpenCV

Audio: Faster-Whisper, SpeechRecognition

LLM: Mistral via Ollama

Frontend: Streamlit

📦 Installation
1. Prerequisites
Python 3.10 (Highly recommended for MediaPipe/TensorFlow stability)

Ollama: Installed and running locally with the Mistral model (ollama pull mistral).

2. Setup Environment
Bash

# Create and activate virtual environment
python -m venv s2s_env
source s2s_env/bin/python  # Mac/Linux

# Install dependencies
pip install -r requirements.txt
3. GPU Acceleration (macOS)
For M-series Macs, install the Metal plugin for faster GRU inference:

Bash

pip install tensorflow-macos tensorflow-metal
🏗️ Project Architecture
Input Layer: Captures audio/text.

Translation Layer: Mistral reorders tokens into ISL syntax (Time → Subject → Object → Verb) and assigns facial expressions.

Data Retrieval: Fetches pre-processed MediaPipe .npy features for each gloss.

Synthesis Layer:

Trimming: Removes "rising" and "dropping" frames to keep hands in signing space.

Bridging: GRU predicts hand paths with 15 frames of temporal context.

Rendering Layer: Generates the final 800x800 MP4 video.

📖 Usage
Start the Ollama server.

Run the Streamlit application:

Bash

streamlit run app.py
Enter a sentence like "I borrow book from bookstore" and click Generate Sign Language Video.
