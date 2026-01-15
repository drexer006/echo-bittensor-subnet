"""
Voice Cloning using Coqui TTS XTTS Model
XTTS (Extended Text-to-Speech) is a state-of-the-art multilingual voice cloning model.
"""

import os
import torch
from TTS.api import TTS
import librosa
import soundfile as sf
import numpy as np
from pathlib import Path
import bittensor as bt

class XTTSVoiceCloner:
    def __init__(self, device=None):
        """
        Initialize XTTS voice cloner.
        
        Args:
            device: Device to run on ('cuda', 'cpu', or None for auto-detection)
        """
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        bt.logging.info(f"Initializing XTTS on {self.device}...")
        # Use XTTS v2 which supports voice cloning
        self.tts = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2", 
                      progress_bar=True, 
                      gpu=(self.device == "cuda"))
        
    def clone_voice(self, reference_audio_path, text, output_path, language="en"):
        """
        Clone voice from reference audio and generate speech from text.
        
        Args:
            reference_audio_path: Path to reference audio file
            text: Text to synthesize in English
            output_path: Path to save output audio
            language: Language code (default: "en" for English)
        
        Returns:
            Path to generated audio file
        """
        try:
            # Ensure output directory exists
            output_dir = os.path.dirname(output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            
            # Generate cloned voice
            bt.logging.info(f"Cloning voice from {reference_audio_path}...")
            bt.logging.info(f"Generating speech for text: {text[:50]}...")
            
            self.tts.tts_to_file(
                text=text,
                file_path=output_path,
                speaker_wav=reference_audio_path,
                language=language
            )
            
            bt.logging.success(f"Voice cloned successfully! Output saved to {output_path}")
            return output_path
            
        except Exception as e:
            bt.logging.error(f"Error in XTTS voice cloning: {str(e)}")
            raise


def main():
    """Example usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description="XTTS Voice Cloning")
    parser.add_argument("--reference_audio", type=str, required=True,
                       help="Path to reference audio file")
    parser.add_argument("--text", type=str, required=True,
                       help="Text to synthesize")
    parser.add_argument("--output", type=str, default="output_xtts.wav",
                       help="Output audio file path")
    parser.add_argument("--language", type=str, default="en",
                       help="Language code (default: en)")
    
    args = parser.parse_args()
    
    cloner = XTTSVoiceCloner()
    cloner.clone_voice(args.reference_audio, args.text, args.output, args.language)


if __name__ == "__main__":
    main()

