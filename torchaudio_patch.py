"""
Compatibility patch for torchaudio >= 2.9 / 2.11+
Restores AudioMetaData and list_audio_backends removed in newer TorchAudio releases,
which pyannote.audio and WhisperX depend upon.
"""
import sys
import types

try:
    import torchaudio

    if not hasattr(torchaudio, "AudioMetaData"):
        class AudioMetaData:
            def __init__(
                self,
                sample_rate: int = 16000,
                num_frames: int = 0,
                num_channels: int = 1,
                bits_per_sample: int = 16,
                encoding: str = "PCM_S",
            ):
                self.sample_rate = sample_rate
                self.num_frames = num_frames
                self.num_channels = num_channels
                self.bits_per_sample = bits_per_sample
                self.encoding = encoding

            def __repr__(self):
                return (
                    f"AudioMetaData(sample_rate={self.sample_rate}, "
                    f"num_frames={self.num_frames}, "
                    f"num_channels={self.num_channels}, "
                    f"bits_per_sample={self.bits_per_sample}, "
                    f"encoding='{self.encoding}')"
                )

        torchaudio.AudioMetaData = AudioMetaData

    if not hasattr(torchaudio, "backend"):
        torchaudio.backend = types.ModuleType("torchaudio.backend")
    if not hasattr(torchaudio.backend, "common"):
        torchaudio.backend.common = types.ModuleType("torchaudio.backend.common")
    torchaudio.backend.common.AudioMetaData = torchaudio.AudioMetaData

    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile", "sox_io"]

except Exception:
    pass
