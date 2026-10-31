---
title: Speech-to-Text & Conversation Intelligence
emoji: 🎙️
colorFrom: indigo
colorTo: blue
sdk: streamlit
sdk_version: 1.37.0
app_file: app.py
pinned: false
license: mit
---

# 🎙️ Speech-to-Text & Conversation Intelligence

An end-to-end conversation intelligence platform built with **Streamlit**, **WhisperX**, **Pyannote.audio**, **NLTK VADER**, and **Groq LLaMA-3**.

The application transcribes multi-speaker audio recordings, aligns timestamps at the word/segment level, performs speaker diarization, evaluates speaker sentiment, and generates an automated LLM conversation review.

---

## 🌟 Key Features

- **Accurate Speech Transcription:** Powered by WhisperX with phonetic alignment for millisecond-level word timestamps.
- **Multi-Speaker Diarization:** Uses Pyannote.audio to identify and distinguish individual voices throughout the audio.
- **Sentiment Analytics by Speaker:** Analyzes tone (Positive, Neutral, Negative) per segment using VADER sentiment analysis and visualizes distribution per speaker.
- **AI Conversation Review:** Leverages Groq's LLaMA-3.1-8B model to generate an executive summary, topic detection, and constructive feedback for each speaker.
- **Instant Demo Mode:** Includes pre-computed sample audio analysis (`AI Advancement.wav`) for zero-wait recruitment previews.
- **Interactive Audio Playback:** Embedded browser audio player to listen along with aligned transcriptions.
- **CSV Data Export:** One-click download of all timestamped segments, speaker labels, and sentiment scores.

---

## 🏗️ Architecture & Pipeline

```text
Audio File (.wav / .mp3)
       │
       ▼
 1. WhisperX (Speech-to-Text)
       │
       ▼
 2. Phonetic Alignment (wav2vec2)
       │
       ▼
 3. Pyannote Diarization (Speaker Identification)
       │
       ▼
 4. VADER Sentiment Engine (Positive / Neutral / Negative)
       │
       ▼
 5. Groq LLaMA-3.1 LLM (Executive Summary & Speaker Review)
       │
       ▼
 6. Streamlit Interactive Dashboard
```

---

## 🚀 Free Deployment Guide (Shareable Resume Link)

### Option 1: Hugging Face Spaces (Recommended for AI Portfolios)
Hugging Face Spaces provides **16 GB of RAM for free**, which effortlessly handles PyTorch and Whisper models without memory issues.

1. Go to [Hugging Face Spaces](https://huggingface.co/spaces) and click **Create new Space**.
2. Set a name (e.g., `speech-to-text-ai`), select **Streamlit** as the Space SDK, and choose **Public** (Free tier).
3. Connect your GitHub repository (`amanshukla4194/Speech-To-Text-AI`) or push this code directly via Git.
4. Navigate to your Space's **Settings** > **Variables and secrets**, and add:
   - `HF_TOKEN`: Your Hugging Face user access token (with read access).
   - `groq_api_key`: Your Groq Cloud API key.
5. Hugging Face will automatically detect `packages.txt` (for FFmpeg) and `requirements.txt`. Within 2–3 minutes, your live URL will be active!

### Option 2: Streamlit Community Cloud
1. Visit [share.streamlit.io](https://share.streamlit.io/) and log in with your GitHub account.
2. Click **New app**, select your repository, branch (`main`), and set Main file path to `app.py`.
3. In **Advanced Settings**, add your environment secrets:
   ```toml
   HF_TOKEN = "your_huggingface_token"
   groq_api_key = "your_groq_api_key"
   ```
4. Click **Deploy**.

---

## 💻 Local Setup & Execution

### Prerequisites
- Python 3.10 or 3.11
- FFmpeg installed and added to PATH
- Optional: CUDA-capable NVIDIA GPU (automatically detected; falls back to CPU if unavailable)

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/amanshukla4194/Speech-To-Text-AI.git
cd Speech-To-Text-AI

python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Environment Variables
Create a `.env` file in the project root:
```env
HF_TOKEN=your_hugging_face_token
groq_api_key=your_groq_api_key
```

### 4. Run the Streamlit Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 📄 License
This project is licensed under the [MIT License](LICENSE).
