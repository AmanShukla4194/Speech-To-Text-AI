import torchaudio_patch  # Compatibility fix for torchaudio AudioMetaData
import os

def process_audio(audio_file_path, status_update=None):
    from audio_to_text import AudioTranscription 
    from sentiment_analysis import SentimentAnalysis
    from speaker_identification import SpeakerNameMapper

    if status_update:
        status_update("Step 1/4: Initializing WhisperX speech engine...")
    transcriber = AudioTranscription()

    if status_update:
        status_update("Step 2/4: Transcribing speech and aligning word timestamps...")
    result = transcriber.transcribe_audio(audio_file_path)
    df = transcriber.convert_to_df(result)
    if df is None or len(df) == 0:
        raise ValueError("Could not extract speech segments from the audio file. Please ensure the audio contains clear speech.")

    if status_update:
        status_update("Step 3/4: Calculating VADER sentiment scores for each utterance...")
    analyzer = SentimentAnalysis(df)
    analyzer.add_sentiment_analysis()
    analyzer.add_sentiment_category()
    df_result = analyzer.save_to_csv('user_sentiment.csv')
    if df_result is not None:
        df = df_result

    if status_update:
        status_update("Step 4/4: Mapping speaker labels and structuring final dataset...")
    mapper = SpeakerNameMapper(df)
    final_df = mapper.map_speakers()
    return final_df

if __name__ == "__main__":
    audio_file_path = "audio_file/AI Advancement.wav"
    process_audio(audio_file_path)
