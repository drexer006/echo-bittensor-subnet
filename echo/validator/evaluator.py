"""
Comprehensive Evaluation Framework
Evaluates text accuracy, intonation, accent similarity, and audio quality.
"""

import os
import librosa
import numpy as np
import soundfile as sf
from pathlib import Path
import json
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))

def _clamp01(x: float) -> float:
    return float(np.clip(x, 0.0, 1.0))
    
class VoiceCloningEvaluator:
    def __init__(self):
        """Initialize the evaluator with necessary models and tools."""
        self.results = {}
        
    def evaluate_text_accuracy(self, reference_text: str, audio_path: str) -> Dict:
        """
        Evaluate if the generated audio matches the input text using ASR.
        
        Args:
            reference_text: Original text that should be in the audio
            audio_path: Path to generated audio file
        
        Returns:
            Dictionary with text accuracy metrics
        """
        try:
            from transformers import pipeline
            
            # Load ASR model
            # Detect device for ASR
            import subprocess
            try:
                has_cuda = subprocess.run(["nvidia-smi"], capture_output=True, timeout=2).returncode == 0
                asr_device = 0 if has_cuda else -1
            except:
                asr_device = -1
            
            asr_pipeline = pipeline(
                "automatic-speech-recognition",
                model="openai/whisper-base",
                device=asr_device
            )
            
            # Transcribe audio
            transcription = asr_pipeline(audio_path)
            predicted_text = transcription["text"].strip().lower()
            reference_lower = reference_text.strip().lower()
            
            # Calculate word error rate (WER) - simplified version
            ref_words = set(reference_lower.split())
            pred_words = set(predicted_text.split())
            
            # Simple accuracy metrics
            word_overlap = len(ref_words.intersection(pred_words))
            word_precision = word_overlap / len(pred_words) if len(pred_words) > 0 else 0
            word_recall = word_overlap / len(ref_words) if len(ref_words) > 0 else 0
            word_f1 = 2 * (word_precision * word_recall) / (word_precision + word_recall) if (word_precision + word_recall) > 0 else 0
            
            # Exact match
            exact_match = 1.0 if predicted_text == reference_lower else 0.0
            
            return {
                "predicted_text": predicted_text,
                "reference_text": reference_lower,
                "word_precision": word_precision,
                "word_recall": word_recall,
                "word_f1": word_f1,
                "exact_match": exact_match,
                "word_overlap_ratio": word_overlap / len(ref_words) if len(ref_words) > 0 else 0
            }
            
        except Exception as e:
            print(f"Warning: Text accuracy evaluation failed: {str(e)}")
            return {
                "predicted_text": "N/A",
                "reference_text": reference_text,
                "word_precision": 0.0,
                "word_recall": 0.0,
                "word_f1": 0.0,
                "exact_match": 0.0,
                "word_overlap_ratio": 0.0,
                "error": str(e)
            }
    
    def evaluate_audio_quality(self, audio_path: str) -> Dict:
        """
        Evaluate audio quality metrics (SNR, duration, sample rate consistency).
        
        Args:
            audio_path: Path to audio file
        
        Returns:
            Dictionary with audio quality metrics
        """
        try:
            audio, sr = librosa.load(audio_path, sr=None)
            
            # Calculate SNR (Signal-to-Noise Ratio) - simplified
            signal_power = np.mean(audio ** 2)
            noise_estimate = np.var(audio - np.mean(audio))
            snr = 10 * np.log10(signal_power / (noise_estimate + 1e-10)) if noise_estimate > 0 else 100
            
            # Duration
            duration = len(audio) / sr
            
            # Check for clipping
            clipping_ratio = np.sum(np.abs(audio) > 0.99) / len(audio)
            
            # Dynamic range
            dynamic_range = np.max(audio) - np.min(audio)
            
            return {
                "sample_rate": sr,
                "duration": duration,
                "snr_db": snr,
                "clipping_ratio": clipping_ratio,
                "dynamic_range": dynamic_range,
                "rms_energy": np.sqrt(np.mean(audio ** 2))
            }
            
        except Exception as e:
            print(f"Warning: Audio quality evaluation failed: {str(e)}")
            return {
                "error": str(e)
            }

    def overall_voice_similarity(
        self,
        speaker_score: float,
        mfcc_cosine_similarity: float,
        pitch_similarity: float,
        *,
        w_speaker: float = 0.70,
        w_mfcc: float = 0.20,
        w_pitch: float = 0.10,
        speaker_sigmoid_scale: float = 1.0,
    ) -> float:
        """
        Returns a single similarity score in [0, 1].
        """

        # 1) Speaker score -> [0,1] via sigmoid (robust to unknown score ranges)
        speaker_sim = _sigmoid(float(speaker_score) * speaker_sigmoid_scale)

        # 2) MFCC cosine [-1,1] -> [0,1]
        mfcc_sim = (float(mfcc_cosine_similarity) + 1.0) / 2.0
        mfcc_sim = _clamp01(mfcc_sim)

        # 3) Pitch similarity -> clamp
        pitch_sim = _clamp01(float(pitch_similarity))

        # 4) Weighted average -> [0,1]
        denom = (w_speaker + w_mfcc + w_pitch) + 1e-12
        overall = (w_speaker * speaker_sim + w_mfcc * mfcc_sim + w_pitch * pitch_sim) / denom
        return _clamp01(overall)
    
    def evaluate_voice_similarity(self, reference_audio_path: str, 
                                   generated_audio_path: str) -> Dict:
        """
        Evaluate voice similarity using speaker embeddings and acoustic features.
        
        Args:
            reference_audio_path: Path to reference voice audio
            generated_audio_path: Path to generated audio
        
        Returns:
            Dictionary with voice similarity metrics
        """
        try:
            from speechbrain.pretrained import SpeakerRecognition
            import torch
            
            # Load speaker recognition model
            verifier = SpeakerRecognition.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir="pretrained_models/spkrec-ecapa-voxceleb"
            )
            
            # Extract embeddings
            score, prediction = verifier.verify_files(
                reference_audio_path, 
                generated_audio_path
            )
            
            # Also compute acoustic feature similarity
            ref_audio, _ = librosa.load(reference_audio_path, sr=16000)
            gen_audio, _ = librosa.load(generated_audio_path, sr=16000)
            
            # Extract MFCC features
            ref_mfcc = librosa.feature.mfcc(y=ref_audio, sr=16000, n_mfcc=13)
            gen_mfcc = librosa.feature.mfcc(y=gen_audio, sr=16000, n_mfcc=13)
            
            # Compute cosine similarity of MFCCs
            ref_mfcc_flat = ref_mfcc.flatten()
            gen_mfcc_flat = gen_mfcc.flatten()
            
            # Pad or trim to same length
            min_len = min(len(ref_mfcc_flat), len(gen_mfcc_flat))
            ref_mfcc_flat = ref_mfcc_flat[:min_len]
            gen_mfcc_flat = gen_mfcc_flat[:min_len]
            
            cosine_sim = np.dot(ref_mfcc_flat, gen_mfcc_flat) / (
                np.linalg.norm(ref_mfcc_flat) * np.linalg.norm(gen_mfcc_flat) + 1e-10
            )
            
            # Pitch similarity (F0)
            ref_f0, voiced_flag_ref, voiced_probs_ref = librosa.pyin(
                ref_audio, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7')
            )
            gen_f0, voiced_flag_gen, voiced_probs_gen = librosa.pyin(
                gen_audio, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7')
            )
            
            # Compare pitch contours
            ref_f0_clean = ref_f0[~np.isnan(ref_f0)]
            gen_f0_clean = gen_f0[~np.isnan(gen_f0)]
            
            pitch_similarity = 0.0
            if len(ref_f0_clean) > 0 and len(gen_f0_clean) > 0:
                # Normalize pitch ranges
                ref_mean = np.mean(ref_f0_clean)
                gen_mean = np.mean(gen_f0_clean)
                pitch_similarity = 1.0 - abs(ref_mean - gen_mean) / (ref_mean + 1e-10)
            
            return {
                "speaker_similarity_score": float(score),
                "speaker_match": bool(prediction),
                "mfcc_cosine_similarity": float(cosine_sim),
                "pitch_similarity": float(pitch_similarity),
                "voice_similarity_score": self.overall_voice_similarity(score, cosine_sim, pitch_similarity)
            }
            
        except Exception as e:
            print(f"Warning: Voice similarity evaluation failed: {str(e)}")
            return {
                "speaker_similarity_score": 0.0,
                "speaker_match": False,
                "mfcc_cosine_similarity": 0.0,
                "pitch_similarity": 0.0,
                "error": str(e)
            }
    
    def evaluate_intonation(self, reference_audio_path: str, 
                           generated_audio_path: str) -> Dict:
        """
        Evaluate intonation similarity using prosodic features.
        
        Args:
            reference_audio_path: Path to reference audio
            generated_audio_path: Path to generated audio
        
        Returns:
            Dictionary with intonation metrics
        """
        try:
            ref_audio, sr_ref = librosa.load(reference_audio_path, sr=22050)
            gen_audio, sr_gen = librosa.load(generated_audio_path, sr=22050)
            
            # Extract pitch (F0)
            ref_f0, _, _ = librosa.pyin(
                ref_audio, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7')
            )
            gen_f0, _, _ = librosa.pyin(
                gen_audio, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7')
            )
            
            # Clean NaN values
            ref_f0_clean = ref_f0[~np.isnan(ref_f0)]
            gen_f0_clean = gen_f0[~np.isnan(gen_f0)]
            
            if len(ref_f0_clean) == 0 or len(gen_f0_clean) == 0:
                return {"intonation_score": 0.0, "error": "No pitch detected"}
            
            # Normalize to same length for comparison
            min_len = min(len(ref_f0_clean), len(gen_f0_clean))
            ref_f0_trimmed = ref_f0_clean[:min_len]
            gen_f0_trimmed = gen_f0_clean[:min_len]
            
            # Compute correlation
            pitch_correlation = np.corrcoef(ref_f0_trimmed, gen_f0_trimmed)[0, 1]
            if np.isnan(pitch_correlation):
                pitch_correlation = 0.0
            
            # Compute mean absolute difference (normalized)
            mean_diff = np.mean(np.abs(ref_f0_trimmed - gen_f0_trimmed))
            mean_ref = np.mean(ref_f0_trimmed)
            normalized_diff = 1.0 - (mean_diff / (mean_ref + 1e-10))
            
            # Extract energy contours
            ref_energy = librosa.feature.rms(y=ref_audio)[0]
            gen_energy = librosa.feature.rms(y=gen_audio)[0]
            
            min_energy_len = min(len(ref_energy), len(gen_energy))
            ref_energy = ref_energy[:min_energy_len]
            gen_energy = gen_energy[:min_energy_len]
            
            energy_correlation = np.corrcoef(ref_energy, gen_energy)[0, 1]
            if np.isnan(energy_correlation):
                energy_correlation = 0.0
            
            # Combined intonation score
            pitch_corr_sim = _clamp01((pitch_correlation + 1.0) / 2.0)
            energy_corr_sim = _clamp01((energy_correlation + 1.0) / 2.0)
            pitch_diff_sim = _clamp01(normalized_diff)
            w_pitch_corr = 0.5
            w_pitch_diff = 0.3
            w_energy = 0.2

            intonation_score = (
                w_pitch_corr * pitch_corr_sim +
                w_pitch_diff * pitch_diff_sim +
                w_energy * energy_corr_sim
            )
            intonation_score = _clamp01(intonation_score)

            return {
                "intonation_score": float(intonation_score),
                "pitch_correlation": float(pitch_correlation),
                "pitch_normalized_diff": float(normalized_diff),
                "energy_correlation": float(energy_correlation),
                "mean_pitch_diff_hz": float(mean_diff)
            }
            
        except Exception as e:
            print(f"Warning: Intonation evaluation failed: {str(e)}")
            return {
                "intonation_score": 0.0,
                "error": str(e)
            }
    
    def evaluate_all(self, reference_audio_path: str, generated_audio_path: str,
                     reference_text: str) -> Dict:
        """
        Run all evaluation metrics.
        
        Args:
            reference_audio_path: Path to reference voice audio
            generated_audio_path: Path to generated audio
            reference_text: Original text that was synthesized
        
        Returns:
            Dictionary with all evaluation results
        """
        
        results = {
            "text_accuracy": self.evaluate_text_accuracy(reference_text, generated_audio_path).get("word_f1", 0.0),
            "audio_quality": 1.0 - min(self.evaluate_audio_quality(generated_audio_path).get("clipping_ratio", 1.0), 1.0),
            "voice_similarity": self.evaluate_voice_similarity(
                reference_audio_path, generated_audio_path
            ).get("voice_similarity_score", 0.0),
            "intonation_score": self.evaluate_intonation(
                reference_audio_path, generated_audio_path
            ).get("intonation_score", 0.0),
        }
        
        # Compute overall score (weighted average)
        overall_score = (
            results["text_accuracy"] * 0.3 +
            results["voice_similarity"] * 0.3 +
            results["intonation_score"] * 0.3 +
            results["audio_quality"] * 0.1
        )
        results["overall_score"] = overall_score
        
        return results

def main():
    """Example usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Voice Cloning Evaluator")
    parser.add_argument("--reference_audio", type=str, required=True,
                       help="Path to reference audio file")
    parser.add_argument("--generated_audio", type=str, required=True,
                       help="Path to generated audio file")
    parser.add_argument("--text", type=str, required=True,
                       help="Reference text that was synthesized")
    parser.add_argument("--output", type=str, default="evaluation_results.json",
                       help="Path to save evaluation results")
    
    args = parser.parse_args()
    
    evaluator = VoiceCloningEvaluator()
    results = evaluator.evaluate_all(
        args.reference_audio,
        args.generated_audio,
        args.text
    )
    
    # Save results
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nEvaluation results saved to {args.output}")


if __name__ == "__main__":
    main()