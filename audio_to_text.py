import whisperx
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from dotenv import load_dotenv
load_dotenv()

import os
import torch

from whisperx.diarize import DiarizationPipeline

hf_token = os.getenv("HF_TOKEN")


class AudioTranscription:
    def __init__(self, batch_size=2):
        # self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.batch_size = batch_size
        # self.compute_type = "float16" if self.device == "cuda" else "int8"

        # 🔥 Force GPU
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available. GPU is required to run this project.")

        self.device = "cuda"
        self.batch_size = batch_size
        self.compute_type = "float16"

        print("Using GPU:", torch.cuda.get_device_name(0))

        # Load Whisper model
        self.model = whisperx.load_model(
            "medium",
            self.device,
            compute_type=self.compute_type
        )

        # Load diarization pipeline (CORRECT FOR 3.7.6)
        self.diarize_model = DiarizationPipeline(
            use_auth_token=hf_token,
            device=self.device
        )

    def transcribe_audio(self, audio_file):

        audio = whisperx.load_audio(audio_file)

        # 1️⃣ Transcribe
        result = self.model.transcribe(
            audio,
            batch_size=self.batch_size
        )

        # 2️⃣ Align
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

        # 3️⃣ Diarize
        diarize_segments = self.diarize_model(audio)

        result = whisperx.assign_word_speakers(
            diarize_segments,
            result
        )

        return result

    def convert_to_df(self, result):
        if result is None:
            return None

        df = pd.DataFrame(result["segments"])
        df = df[["start", "end", "text", "speaker"]]
        return df
