"""
Voice Cloning using Tortoise TTS
Tortoise is a high-quality text-to-speech system with strong voice cloning capabilities.
"""

import os
import torch
import torchaudio
import numpy as np
from pathlib import Path
import sys
import bittensor as bt

class TortoiseVoiceCloner:
    def __init__(self, device=None):
        """
        Initialize Tortoise TTS voice cloner.
        
        Args:
            device: Device to run on ('cuda', 'cpu', or None for auto-detection)
        """
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        bt.logging.info(f"Initializing Tortoise TTS on {self.device}...")
        try:
            # Import tortoise TTS
            from tortoise.api import TextToSpeech
            
            self.tts = TextToSpeech()
            bt.logging.success("Tortoise TTS initialized successfully")
        except ImportError:
            bt.logging.warning("Warning: Tortoise TTS not installed. Install with: pip install tortoise-tts")
            self.tts = None
        
    def clone_voice(self, reference_audio_path, text, output_path, 
                   voice_samples=None, k=1, diffusion_iterations=100, 
                   cond_free=True, temperature=0.8, half=False):
        """
        Clone voice from reference audio and generate speech from text.
        
        Args:
            reference_audio_path: Path to reference audio file
            text: Text to synthesize in English
            output_path: Path to save output audio
            voice_samples: Optional list of voice sample paths (if None, uses reference_audio_path)
            k: Number of candidates to generate (best one will be selected)
            diffusion_iterations: Number of diffusion steps (higher = better quality, slower)
            cond_free: Whether to use classifier-free guidance
            temperature: Sampling temperature
            half: Use half precision (faster, less memory)
        
        Returns:
            Path to generated audio file
        """
        if self.tts is None:
            raise ImportError("Tortoise TTS is not installed. Install with: pip install tortoise-tts")
        
        try:
            # Ensure output directory exists
            output_dir = os.path.dirname(output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            
            # Use reference audio as voice sample if not provided
            if voice_samples is None:
                voice_samples = [reference_audio_path]
            
            bt.logging.info(f"Loading voice samples: {voice_samples}")
            bt.logging.info(f"Generating speech for text: {text[:50]}...")
            
            # Generate speech with voice cloning
            gen, dbg_state = self.tts.tts_with_preset(
                text,
                voice_samples=voice_samples,
                conditioning_latents=None,
                preset="high_quality",  # Options: "ultra_fast", "fast", "standard", "high_quality"
                k=k,
                use_deterministic_seed=None,
                return_deterministic_state=False,
                cvvp_amount=0.0,
                seed=None,
                num_autoregressive_samples=k,
                diffusion_iterations=diffusion_iterations,
                cond_free=cond_free,
                temperature=temperature,
                half=half
            )
            
            # Save the best candidate (first one)
            torchaudio.save(output_path, gen.squeeze(0).cpu(), 24000)
            
            bt.logging.success(f"Voice cloned successfully! Output saved to {output_path}")
            return output_path
            
        except Exception as e:
            print(f"Error in Tortoise voice cloning: {str(e)}")
            raise


def main():
    """Example usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Tortoise TTS Voice Cloning")
    parser.add_argument("--reference_audio", type=str, required=True,
                       help="Path to reference audio file")
    parser.add_argument("--text", type=str, required=True,
                       help="Text to synthesize")
    parser.add_argument("--output", type=str, default="output_tortoise.wav",
                       help="Output audio file path")
    parser.add_argument("--diffusion_iterations", type=int, default=100,
                       help="Number of diffusion iterations")
    
    args = parser.parse_args()
    
    cloner = TortoiseVoiceCloner()
    cloner.clone_voice(
        args.reference_audio, 
        args.text, 
        args.output,
        diffusion_iterations=args.diffusion_iterations
    )


if __name__ == "__main__":
    main()

