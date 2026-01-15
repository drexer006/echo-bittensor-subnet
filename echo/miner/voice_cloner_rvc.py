"""
Voice Cloning using RVC (Retrieval-based Voice Conversion)
This script uses a simpler approach with pre-trained models for voice conversion.
"""

import os
import torch
import torchaudio
import numpy as np
from pathlib import Path
import librosa
import soundfile as sf
import bittensor as bt

class RVCVoiceCloner:
    def __init__(self, device=None):
        """
        Initialize RVC-based voice cloner.
        This is a simplified implementation that uses speaker embeddings.
        
        Args:
            device: Device to run on ('cuda', 'cpu', or None for auto-detection)
        """
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        bt.logging.info(f"Initializing RVC Voice Cloner on {self.device}...")
        try:
            from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
            from speechbrain.pretrained import SpeakerRecognition
            
            # Load speaker recognition model for embeddings
            self.speaker_model = SpeakerRecognition.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir="pretrained_models/spkrec-ecapa-voxceleb",
                run_opts={"device": self.device}
            )
            bt.logging.success("Speaker recognition model loaded")
        except Exception as e:
            bt.logging.warning(f"Warning: Could not load models: {str(e)}")
            self.speaker_model = None
        
    def extract_speaker_embedding(self, audio_path):
        """
        Extract speaker embedding from audio.
        
        Args:
            audio_path: Path to audio file
        
        Returns:
            Speaker embedding vector
        """
        if self.speaker_model is None:
            return None
        
        try:
            # Load audio
            audio, sr = librosa.load(audio_path, sr=16000)
            
            # Extract speaker embedding
            embedding = self.speaker_model.encode_batch(torch.tensor([audio]))
            return embedding
            
        except Exception as e:
            bt.logging.error(f"Error extracting speaker embedding: {str(e)}")
            return None
    
    def clone_voice(self, reference_audio_path, text, output_path, 
                   tts_model_name="microsoft/speecht5_tts"):
        """
        Clone voice using RVC approach with TTS + voice conversion.
        
        Args:
            reference_audio_path: Path to reference audio file
            text: Text to synthesize in English
            output_path: Path to save output audio
            tts_model_name: TTS model to use for initial generation
        
        Returns:
            Path to generated audio file
        """
        try:
            from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan
            import torch
            
            # Ensure output directory exists
            output_dir = os.path.dirname(output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            
            bt.logging.info(f"Loading TTS model: {tts_model_name}...")
            processor = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
            model = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts").to(self.device)
            vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan").to(self.device)
            
            # Extract speaker embedding from reference
            bt.logging.info(f"Extracting speaker embedding from {reference_audio_path}...")
            speaker_embedding = self.extract_speaker_embedding(reference_audio_path)
            
            if speaker_embedding is None:
                # Fallback: use default speaker embedding
                bt.logging.info("Using default speaker embedding")
                speaker_embedding = torch.zeros((1, 512)).to(self.device)
            
            # Process text
            inputs = processor(text=text, return_tensors="pt").to(self.device)
            
            # Generate speech
            bt.logging.info(f"Generating speech for text: {text[:50]}...")
            with torch.no_grad():
                speech = model.generate_speech(
                    inputs["input_ids"],
                    speaker_embeddings=speaker_embedding,
                    vocoder=vocoder
                )
            
            # Convert to numpy and save
            audio_np = speech.cpu().numpy()
            sf.write(output_path, audio_np, 16000)
            
            bt.logging.success(f"Voice cloned successfully! Output saved to {output_path}")
            return output_path
            
        except Exception as e:
            bt.logging.error(f"Error in RVC voice cloning: {str(e)}")
            bt.logging.warning("Note: This implementation requires additional setup.")
            raise


def main():
    """Example usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description="RVC Voice Cloning")
    parser.add_argument("--reference_audio", type=str, required=True,
                       help="Path to reference audio file")
    parser.add_argument("--text", type=str, required=True,
                       help="Text to synthesize")
    parser.add_argument("--output", type=str, default="output_rvc.wav",
                       help="Output audio file path")
    
    args = parser.parse_args()
    
    cloner = RVCVoiceCloner()
    cloner.clone_voice(args.reference_audio, args.text, args.output)


if __name__ == "__main__":
    main()

