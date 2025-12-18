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


async def reward(data: dict, response: bt.Synapse, uid: int) -> float:
    """
    Reward the miner response to the voice clone task. This method returns a reward
    value for the miner, which is used to update the miner's score.

    Returns:
    - float: The reward value for the miner.
    """
    bt.logging.info(f"Rewarding miner response: {response}, uid: {uid}")
    if response.result_url is None:
        return 0.0
    
    # Download the result
    result = await download_to_cache(response.result_url)
    if result is None or not os.path.exists(result):
        return 0.0
    
    return 1.0

async def get_rewards(
    self,
    data: dict,
    responses: List[bt.Synapse],
    uids: List[int],
) -> np.ndarray:
    """
    Returns an array of rewards for the given voice clone task and responses.

    Args:
    - data (dict): The data to execute.
    - responses (List[bt.Synapse]): A list of responses from the miner.
    - uids (List[int]): A list of uids of the miners.

    Returns:
    - np.ndarray: An array of rewards for the given data and responses.
    """
    # Get all the reward results by iteratively calling your reward() function.
    rewards = []
    for response, uid in zip(responses, uids):
        reward = await reward(data, response, uid)
        rewards.append(reward)
    return np.array(rewards)
