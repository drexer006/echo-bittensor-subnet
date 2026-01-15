# The MIT License (MIT)
# Copyright © 2025 EchoIC Labs

# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the “Software”), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.

# THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.
import os
import numpy as np
from typing import List
import bittensor as bt
from echo.utils import download_to_cache
from echo.protocol import ScoreThresholds

async def evaluate(evaluator, original_voice_path: str, transcript: str, response: bt.Synapse, uid: int) -> dict:
    """
    Evaluate the miner response to the voice clone task.

    Returns:
    - dict: The evaluation results dictionary.
    """
    try:
        result_url = response.result_url
        bt.logging.info(f"Evaluating miner_uid: {uid} response: {result_url}")
        
        if result_url is None:
            return {}
        
        # Download the result
        result = await download_to_cache(result_url)
        if result is None or not os.path.exists(result):
            return {}

        evaluation_results = evaluator.evaluate_all(
            reference_audio_path=original_voice_path,
            generated_audio_path=result,
            reference_text=transcript,
        )
        # Print evaluation results in a user-friendly way
        bt.logging.info("Evaluation Results:")
        for key, value in evaluation_results.items():
            bt.logging.info(f"  {key}: {value}")
        return evaluation_results

    except Exception as e:
        bt.logging.error(f"Failed to evaluate miner_uid: {uid} {e}")
        return {}

async def get_rewards(
    self,
    original_voice_path: str,
    transcript: str,
    timeout: int,
    responses: List[bt.Synapse],
    uids: List[int],
) -> np.ndarray:
    """
    Returns an array of rewards for the given voice clone task and responses.

    Args:
    - original_voice_path (str): The path to the original voice.
    - transcript (str): The transcription string.
    - timeout (int): The timeout for the voice clone task.
    - responses (List[bt.Synapse]): A list of responses from the miner.
    - uids (List[int]): A list of uids of the miners.

    Returns:
    - np.ndarray: An array of rewards for the given original voice, transcript, and responses.
    """
    # Get all the reward results by iteratively calling your reward() function.
    rewards = []
    all_evaluation_results = []
    for response, uid in zip(responses, uids):
        evaluation_results = await evaluate(self.evaluator, original_voice_path, transcript, response, uid)
        
        # Log evaluation metrics to wandb
        if self.wandb is not None and evaluation_results:
            try:
                log_dict = {}
                for key, value in evaluation_results.items():
                    if isinstance(value, (int, float)):
                        log_dict[f"evaluation/uid_{uid}_{key}"] = float(value)
                self.wandb.log(log_dict, step=self.step)
            except Exception as e:
                bt.logging.warning(f"Failed to log evaluation metrics to wandb: {e}")
        
        all_evaluation_results.append(evaluation_results)
        
        # Apply score thresholds and log failures
        thresholds = [
            ("overall_score", ScoreThresholds().min_overall, "overall score"),
            # ("text_accuracy", ScoreThresholds().min_textacc, "text accuracy"),
            # ("voice_similarity", ScoreThresholds().min_similarity, "voice similarity"),
            # ("intonation_score", ScoreThresholds().min_intonation, "intonation score"),
            # ("audio_quality", ScoreThresholds().min_quality, "audio quality"),
        ]
        met_all = True
        for key, threshold, desc in thresholds:
            value = evaluation_results.get(key, 0.0)
            if value < threshold:
                bt.logging.info(f"Miner_uid: {uid} failed to meet {desc} threshold of {threshold}, assigning 0 reward")
                rewards.append(timeout) # timeout means 0 reward
                met_all = False
                break
        if met_all:
            rewards.append(response.axon.process_time)
    
    # Log aggregated evaluation metrics to wandb
    if self.wandb is not None and all_evaluation_results:
        try:
            aggregated_metrics = {}
            for key in ["overall_score", "text_accuracy", "voice_similarity", "intonation_score", "audio_quality"]:
                values = [r.get(key, 0.0) for r in all_evaluation_results if r and isinstance(r.get(key), (int, float))]
                if values:
                    aggregated_metrics[f"evaluation/mean_{key}"] = float(np.mean(values))
                    aggregated_metrics[f"evaluation/max_{key}"] = float(np.max(values))
                    aggregated_metrics[f"evaluation/min_{key}"] = float(np.min(values))
            if aggregated_metrics:
                self.wandb.log(aggregated_metrics, step=self.step)
        except Exception as e:
            bt.logging.warning(f"Failed to log aggregated evaluation metrics to wandb: {e}")
    
    return np.array(rewards)
