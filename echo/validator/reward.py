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

async def evaluate(original_voice_path: str, transcript: str, response: bt.Synapse, uid: int) -> float:
    """
    Evaluate the miner response to the voice clone task.

    Returns:
    - float: The overall score of the miner's response.
    """
    bt.logging.info(f"Evaluating miner_uid: {uid} response: {response}")
    if response.result_url is None:
        return 0.0
    
    # Download the result
    result = await download_to_cache(response.result_url)
    if result is None or not os.path.exists(result):
        return 0.0

    evaluation_results = self.evaluator.evaluate_all(
        reference_audio=original_voice_path,
        generated_audio=result,
        text=transcript,
    )
    # Print evaluation results in a user-friendly way
    bt.logging.info("Evaluation Results:")
    for key, value in evaluation_results.items():
        bt.logging.info(f"  {key}: {value}")
    
    return evaluation_results

async def get_rewards(
    self,
    original_voice_path: str,
    transcript_path: str,
    responses: List[bt.Synapse],
    uids: List[int],
) -> np.ndarray:
    """
    Returns an array of rewards for the given voice clone task and responses.

    Args:
    - original_voice_path (str): The path to the original voice.
    - transcript_path (str): The path to the transcript.
    - responses (List[bt.Synapse]): A list of responses from the miner.
    - uids (List[int]): A list of uids of the miners.

    Returns:
    - np.ndarray: An array of rewards for the given original voice, transcript, and responses.
    """
    # Get all the reward results by iteratively calling your reward() function.
    rewards = []
    for response, uid in zip(responses, uids):
        evaluation_results = await evaluate(original_voice_path, transcript_path, response, uid)
        # Apply score thresholds and log failures
        thresholds = [
            ("overall_score", ScoreThresholds.min_overall, "overall score"),
            ("text_accuracy", ScoreThresholds.min_textacc, "text accuracy"),
            ("voice_similarity", ScoreThresholds.min_similarity, "voice similarity"),
            ("intonation_score", ScoreThresholds.min_intonation, "intonation score"),
            ("audio_quality", ScoreThresholds.min_quality, "audio quality"),
        ]
        met_all = True
        for key, threshold, desc in thresholds:
            value = evaluation_results.get(key, 0.0)
            if value < threshold:
                bt.logging.info(f"Miner_uid: {uid} failed to meet {desc} threshold of {threshold}, assigning 0 reward")
                rewards.append(0.0)
                met_all = False
                break
        if met_all:
            rewards.append(response.axon.process_time)
    return np.array(rewards)
