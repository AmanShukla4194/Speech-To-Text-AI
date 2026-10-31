import torchaudio_patch  # Compatibility fix for torchaudio AudioMetaData
import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from feedback_generation import ConversationReviewer
from main import process_audio

# Configure page metadata
st.set_page_config(
    page_title="Speech-To-Text & Conversation Intelligence",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom header styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #6c757d;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: rgba(240, 242, 246, 0.5);
        border-radius: 10px;
        padding: 15px;
        border: 1px solid rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

img_path = "hq720.jpg"


def save_uploaded_file(uploaded_file):
    try:
        os.makedirs("uploaded_files", exist_ok=True)
        file_path = os.path.join("uploaded_files", uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        return file_path
    except Exception as e:
        st.error(f"Error saving file: {e}")
        return None


def get_conversation(df):
    conversation = ""
    for _, row in df.iterrows():
        speaker = row.get('speaker', 'Unknown')
        text = row.get('text', '')
        conversation += f"{speaker}: {text}\n"
    return conversation


@st.cache_data(show_spinner=False)
def load_precomputed_data():
    if os.path.exists("user_sentiment.csv"):
        try:
            return pd.read_csv("user_sentiment.csv")
        except Exception:
            return None
    return None


def display_analytics(df, audio_path=None):
    if df is None or df.empty:
        st.warning("No transcription data to display.")
        return

    # Audio player preview if available
    if audio_path and os.path.exists(audio_path):
        st.write("##### 🎧 Audio Playback")
        st.audio(audio_path)

    # Top KPI metrics
    col1, col2, col3, col4 = st.columns(4)
    total_segments = len(df)
    unique_speakers = df['speaker'].nunique() if 'speaker' in df.columns else 0
    top_speaker = df['speaker'].mode()[0] if 'speaker' in df.columns and not df['speaker'].empty else "N/A"
    dominant_sentiment = df['sentiment_category'].mode()[0] if 'sentiment_category' in df.columns and not df['sentiment_category'].empty else "N/A"

    with col1:
        st.metric("Total Segments", total_segments)
    with col2:
        st.metric("Speakers Identified", unique_speakers)
    with col3:
        st.metric("Most Active Speaker", top_speaker)
    with col4:
        st.metric("Dominant Sentiment", dominant_sentiment)

    st.markdown("---")

    # Tabs for organized viewing
    tab1, tab2, tab3 = st.tabs([
        "📋 Transcription & Speaker Diarization",
        "📊 Speaker Sentiment Analysis",
        "🤖 AI Conversation Review (LLM)"
    ])

    with tab1:
        st.subheader("Timestamped Transcript with Speaker Diarization")
        display_cols = [c for c in ['start', 'end', 'speaker', 'text', 'sentiment_category'] if c in df.columns]
        st.dataframe(df[display_cols], width="stretch", height=420)

        # CSV Download button
        csv_data = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Transcript & Sentiment (CSV)",
            data=csv_data,
            file_name="speech_analysis_results.csv",
            mime="text/csv"
        )

    with tab2:
        st.subheader("Sentiment Distribution by Speaker")
        if 'sentiment_category' in df.columns and 'speaker' in df.columns:
            fig, ax = plt.subplots(figsize=(10, 4.5))
            palette = {"Positive": "#2ecc71", "Neutral": "#95a5a6", "Negative": "#e74c3c"}
            present_categories = df['sentiment_category'].unique()
            color_map = {k: v for k, v in palette.items() if k in present_categories}

            sns.countplot(
                data=df,
                x='speaker',
                hue='sentiment_category',
                palette=color_map if color_map else None,
                ax=ax
            )
            ax.set_title("Speech Segments Sentiment Distribution", fontsize=12, fontweight="bold")
            ax.set_xlabel("Speaker", fontsize=10)
            ax.set_ylabel("Segment Count", fontsize=10)
            ax.grid(axis='y', linestyle='--', alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.info("Sentiment categories are not available for this dataset.")

    with tab3:
        st.subheader("Automated Conversation Intelligence Review")
        with st.spinner("Analyzing conversation with Groq LLM..."):
            conversation_reviewer = ConversationReviewer()
            conversation = get_conversation(df)
            review_output = conversation_reviewer.review_conversation(conversation)

        st.markdown(review_output)


# Header & Banner
st.markdown('<div class="main-title">🎙️ Speech-to-Text & Conversation Intelligence</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Real-time Audio Transcription, Speaker Diarization, VADER Sentiment Analysis & Groq LLM Review</div>', unsafe_allow_html=True)

if os.path.exists(img_path):
    try:
        st.image(img_path, caption="Audio Intelligence Pipeline", width="stretch")
    except TypeError:
        st.image(img_path, caption="Audio Intelligence Pipeline")

# Sidebar navigation
st.sidebar.title("🎛️ Control Panel")
option = st.sidebar.radio("Select Audio Source", ("Use Default Sample Audio", "Upload an Audio File"))

if option == "Use Default Sample Audio":
    default_audio_path = "audio_file/AI Advancement.wav"
    st.sidebar.info("Audio: 'AI Advancement.wav' (Tech industry discussion sample)")

    run_mode = st.sidebar.radio(
        "Execution Mode",
        ("Instant Precomputed Demo", "Run Full AI Pipeline Live")
    )

    if run_mode == "Instant Precomputed Demo":
        precomputed_df = load_precomputed_data()
        if precomputed_df is not None:
            st.success("Loaded precomputed analysis for sample audio.")
            display_analytics(precomputed_df, default_audio_path)
        else:
            st.info("Precomputed data not found. Running live AI pipeline...")
            with st.status("Executing Full AI Pipeline in Real-Time...", expanded=True) as status:
                status.write("📥 Loading audio file...")
                df = process_audio(default_audio_path, status_update=lambda msg: status.write(f"🔄 {msg}"))
                status.update(label="✅ Processing complete!", state="complete", expanded=False)
            display_analytics(df, default_audio_path)
    else:
        st.sidebar.caption("⚡ Live processing actually runs WhisperX, Diarization, and VADER on the audio file from scratch.")
        if st.sidebar.button("🚀 Start Live Processing", type="primary"):
            with st.status("🧠 Executing Full AI Pipeline in Real-Time...", expanded=True) as status:
                status.write("📥 Loading audio file: 'AI Advancement.wav'...")
                df = process_audio(default_audio_path, status_update=lambda msg: status.write(f"🔄 {msg}"))
                status.write("📊 Finalizing speaker timestamps and sentiment metrics...")
                status.update(label="✅ Live AI Pipeline Execution Complete!", state="complete", expanded=False)
            display_analytics(df, default_audio_path)
        else:
            st.info("Click 'Start Live Processing' in the sidebar to run the full WhisperX pipeline live.")

elif option == "Upload an Audio File":
    st.sidebar.caption("💡 **Tip:** For optimal performance on cloud CPU, please upload audio clips under **1–2 minutes** (or < 10MB).")
    uploaded_file = st.sidebar.file_uploader("Upload an audio file", type=["wav", "mp3"])

    if uploaded_file is not None:
        file_path = save_uploaded_file(uploaded_file)
        if file_path:
            st.sidebar.success(f"Uploaded: {uploaded_file.name}")
            st.sidebar.info("⏱️ **Cloud Notice:** Processing runs on shared CPU. Short clips under 1–2 minutes process in ~20–45s.")

            if st.sidebar.button("🚀 Transcribe & Analyze", type="primary"):
                df = None
                with st.status("🧠 Processing Uploaded Audio with Full AI Stack...", expanded=True) as status:
                    try:
                        status.write("📥 Reading uploaded file...")
                        df = process_audio(file_path, status_update=lambda msg: status.write(f"🔄 {msg}"))
                        status.write("📊 Finalizing speaker timestamps and sentiment metrics...")
                        status.update(label="✅ Audio processing complete!", state="complete", expanded=False)
                    except Exception as e:
                        status.update(label="❌ Pipeline encountered an error", state="error")
                        st.error(f"Error during audio processing: {e}")

                if df is not None:
                    st.session_state["uploaded_analysis"] = (df, file_path)

            if "uploaded_analysis" in st.session_state and st.session_state["uploaded_analysis"][1] == file_path:
                saved_df, saved_path = st.session_state["uploaded_analysis"]
                display_analytics(saved_df, saved_path)
            else:
                st.info("Click 'Transcribe & Analyze' in the sidebar to begin processing your uploaded audio.")
    else:
        st.info("Please upload a `.wav` or `.mp3` audio file in the sidebar to analyze.")
