import torchaudio_patch  # Compatibility fix for torchaudio AudioMetaData
import os
import shutil
import warnings
from pathlib import Path

import pandas as pd
import torch
import whisperx

try:
    from whisperx.diarize import DiarizationPipeline
except ImportError:
    DiarizationPipeline = None

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

warnings.filterwarnings("ignore")

def _get_token():
    val = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
    if not val:
        try:
            import streamlit as st
            val = st.secrets.get("HF_TOKEN") or st.secrets.get("HUGGINGFACE_TOKEN")
        except Exception:
            pass
    return val

hf_token = _get_token()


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

        self.diarize_model = None
        if DiarizationPipeline is not None and hf_token:
            print(f"Loading Diarization pipeline on {self.device}...")
            try:
                self.diarize_model = DiarizationPipeline(token=hf_token, device=self.device)
            except TypeError:
                try:
                    self.diarize_model = DiarizationPipeline(use_auth_token=hf_token, device=self.device)
                except Exception as e:
                    print(f"Notice: DiarizationPipeline init warning: {e}")
            except Exception as e:
                print(f"Notice: Pyannote diarization model requires accepting terms at https://hf.co/pyannote/speaker-diarization-community-1: {e}")
        else:
            print("Notice: Diarization pipeline skipped (HF_TOKEN not set or DiarizationPipeline unavailable).")

    def transcribe_audio(self, audio_file, max_duration_sec=180):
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

        # Cloud stability guard: cap large audio files to max_duration_sec
        sample_rate = 16000
        total_sec = len(audio) / sample_rate
        if max_duration_sec and total_sec > max_duration_sec:
            print(f"Notice: Audio duration ({total_sec:.1f}s) exceeds {max_duration_sec}s limit. Trimming to first {max_duration_sec}s for cloud CPU stability.")
            audio = audio[: int(max_duration_sec * sample_rate)]

        print("Transcribing audio...")
        result = self.model.transcribe(
            audio,
            batch_size=self.batch_size
        )

        lang = result.get("language", "en")
        print(f"Aligning transcript for language: {lang}...")
        try:
            model_a, metadata = whisperx.load_align_model(
                language_code=lang,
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
            # Free alignment model memory immediately
            del model_a
            import gc
            gc.collect()
        except Exception as e:
            print(f"Warning during alignment: {e}")

        # Speaker Diarization
        if self.diarize_model is not None:
            print("Performing speaker diarization...")
            try:
                diarize_segments = self.diarize_model(audio)
                result = whisperx.assign_word_speakers(
                    diarize_segments,
                    result
                )
            except Exception as e:
                print(f"Warning during diarization: {e}")
                self._assign_fallback_speakers(result)
        else:
            self._assign_fallback_speakers(result)

        return result

    def _assign_fallback_speakers(self, result):
        # Assign alternating speakers if diarization is not available
        segments = result.get("segments", [])
        for i, segment in enumerate(segments):
            if "speaker" not in segment or not segment["speaker"]:
                segment["speaker"] = f"Speaker {(i % 2) + 1:02d}"

    def convert_to_df(self, result):
        if result is None or "segments" not in result:
            return None

        df = pd.DataFrame(result["segments"])
        for col in ["start", "end", "text", "speaker"]:
            if col not in df.columns:
                df[col] = "Speaker 01" if col == "speaker" else ""

        df = df[["start", "end", "text", "speaker"]]
        return df
