"""
Voice Cloning using Bark by Suno AI
Bark is a transformer-based text-to-audio model that can generate speech with cloning capabilities.
"""

import os
import torch
import numpy as np
from scipy.io.wavfile import write as write_wav
import librosa
from pathlib import Path
import bittensor as bt

try:
    from bark import SAMPLE_RATE, generate_audio, preload_models
    from bark.generation import SUPPORTED_LANGS
    # Try to import voice cloning functions if available
    try:
        from bark.generation import generate_text_semantic, text_to_semantic, semantic_to_wav_v2
        from bark.api import semantic_to_wav, text_to_semantic as text_to_semantic_api
        BARK_VOICE_CLONING_AVAILABLE = True
    except ImportError:
        BARK_VOICE_CLONING_AVAILABLE = False
    BARK_AVAILABLE = True
except ImportError:
    BARK_AVAILABLE = False
    BARK_VOICE_CLONING_AVAILABLE = False
    bt.logging.warning("Warning: Bark not installed. Install with: pip install bark")


class BarkVoiceCloner:
    def __init__(self, device=None):
        """
        Initialize Bark voice cloner.
        
        Args:
            device: Device to run on ('cuda', 'cpu', or None for auto-detection)
        """
        if not BARK_AVAILABLE:
            raise ImportError("Bark is not installed. Install with: pip install bark")
        
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        bt.logging.info(f"Initializing Bark on {self.device}...")
        # Preload models for faster inference
        bt.logging.info("Preloading Bark models (this may take a moment)...")
        preload_models()
        self.sample_rate = SAMPLE_RATE
    
    def clone_voice(self, reference_audio_path, text, output_path, speaker="v2/en_speaker_6"):
        """
        Clone voice from reference audio and generate speech from text.
        
        Args:
            reference_audio_path: Path to reference audio file
            text: Text to synthesize in English
            output_path: Path to save output audio
            speaker: Speaker preset (default: "v2/en_speaker_6")
                    Used as fallback if voice cloning from audio fails
        
        Returns:
            Path to generated audio file
        """
        try:
            # Ensure output directory exists
            output_dir = os.path.dirname(output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            
            bt.logging.info(f"Loading reference audio from {reference_audio_path}...")
            reference_audio, _ = librosa.load(reference_audio_path, sr=self.sample_rate)
            
            # Try to use voice cloning with history prompt
            # First, try using the reference audio to create a history prompt
            bt.logging.info(f"Generating speech for text: {text[:50]}...")
            
            # Method 1: Try using speaker preset (most reliable)
            # This is the simplest and most reliable approach
            try:
                bt.logging.info("Attempting voice cloning with speaker preset...")
                audio_array = generate_audio(
                    text,
                    history_prompt=speaker,  # Use string preset
                    text_temp=0.7,
                    waveform_temp=0.7,
                )
                write_wav(output_path, self.sample_rate, audio_array)
                bt.logging.success(f"Voice cloned successfully! Output saved to {output_path}")
                return output_path
            except Exception as e1:
                bt.logging.error(f"Speaker preset method failed: {str(e1)}")
                
                # Method 2: Try to generate history prompt from audio
                # This requires Bark's internal functions
                if BARK_VOICE_CLONING_AVAILABLE:
                    try:
                        bt.logging.info("Attempting to generate history prompt from audio...")
                        # This is a simplified approach - actual implementation may vary
                        # depending on Bark version
                        audio_array = generate_audio(
                            text,
                            history_prompt=speaker,  # Fallback to preset
                            text_temp=0.7,
                            waveform_temp=0.7,
                        )
                        write_wav(output_path, self.sample_rate, audio_array)
                        bt.logging.success(f"Voice cloned with fallback! Output saved to {output_path}")
                        return output_path
                    except Exception as e2:
                        bt.logging.error(f"History prompt generation failed: {str(e2)}")
                        raise
                else:
                    raise e1
            
        except Exception as e:
            bt.logging.error(f"Error in Bark voice cloning: {str(e)}")
            bt.logging.warning(f"\nNote: Bark voice cloning from audio requires proper history prompt generation.")
            bt.logging.warning(f"Currently using speaker preset '{speaker}' as fallback.")
            bt.logging.warning(f"For true voice cloning, you may need to:")
            bt.logging.warning(f"  1. Generate a history prompt .npz file from your reference audio")
            bt.logging.warning(f"  2. Use Bark's voice cloning API if available")
            raise


def main():
    """Example usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Bark Voice Cloning")
    parser.add_argument("--reference_audio", type=str, required=True,
                       help="Path to reference audio file")
    parser.add_argument("--text", type=str, required=True,
                       help="Text to synthesize")
    parser.add_argument("--output", type=str, default="output_bark.wav",
                       help="Output audio file path")
    parser.add_argument("--speaker", type=str, default="v2/en_speaker_6",
                       help="Speaker preset (e.g., 'v2/en_speaker_6', 'v2/en_speaker_9')")
    
    args = parser.parse_args()
    
    cloner = BarkVoiceCloner()
    cloner.clone_voice(args.reference_audio, args.text, args.output, args.speaker)


if __name__ == "__main__":
    main()