import os
import shutil
import warnings
from pathlib import Path

import pandas as pd
import torch
import whisperx
from dotenv import load_dotenv
from whisperx.diarize import DiarizationPipeline

warnings.filterwarnings("ignore")
load_dotenv()

hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")


class AudioTranscription:
    def __init__(self, batch_size=2):
        # Auto-detect CUDA GPU, fallback to CPU
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = batch_size
        self.compute_type = "float16" if self.device == "cuda" else "int8"

        if self.device == "cuda":
            print(f"Using GPU: {torch.cuda.get_device_name(0)}")
            model_name = "medium"
        else:
            print("CUDA not available. Using CPU with int8 precision and 'base' model for speed.")
            model_name = "base"

        print(f"Loading WhisperX model '{model_name}' on {self.device}...")
        self.model = whisperx.load_model(
            model_name,
            self.device,
            compute_type=self.compute_type
        )

        if not hf_token:
            print("Warning: HF_TOKEN is not set. Speaker diarization requires a Hugging Face token.")

        print(f"Loading Diarization pipeline on {self.device}...")
        self.diarize_model = DiarizationPipeline(
            use_auth_token=hf_token,
            device=self.device
        )

    def transcribe_audio(self, audio_file):
        audio_path = Path(audio_file)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path.resolve()}")

        if shutil.which("ffmpeg") is None:
            raise RuntimeError(
                "FFmpeg is not installed or is not available in PATH. "
                "Please install FFmpeg or ensure it is added to your environment."
            )

        print(f"Loading audio from {audio_path.name}...")
        audio = whisperx.load_audio(str(audio_path))

        print("Transcribing audio...")
        result = self.model.transcribe(
            audio,
            batch_size=self.batch_size
        )

        print(f"Aligning transcript for language: {result.get('language', 'en')}...")
        model_a, metadata = whisperx.load_align_model(
            language_code=result["language"],
            device=self.device
        )

        result = whisperx.align(
            result["segments"],
            model_a,
            metadata,
            audio,
            self.device,
            return_char_alignments=False
        )

        print("Performing speaker diarization...")
        try:
            diarize_segments = self.diarize_model(audio)
            result = whisperx.assign_word_speakers(
                diarize_segments,
                result
            )
        except Exception as e:
            print(f"Warning during diarization: {e}")
            # If diarization fails, assign default speaker labels so pipeline continues
            for segment in result.get("segments", []):
                if "speaker" not in segment:
                    segment["speaker"] = "SPEAKER_00"

        return result

    def convert_to_df(self, result):
        if result is None or "segments" not in result:
            return None

        df = pd.DataFrame(result["segments"])
        # Ensure expected columns exist
        for col in ["start", "end", "text", "speaker"]:
            if col not in df.columns:
                df[col] = "Unknown" if col == "speaker" else ""

        df = df[["start", "end", "text", "speaker"]]
        return df
