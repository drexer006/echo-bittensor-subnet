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

import time
import asyncio
import numpy as np
import bittensor as bt

from echo.protocol import HelloWorld, CloneVoice
from echo.validator.reward import get_rewards
from echo.utils.uids import get_random_uids, get_all_miner_uids
from echo.validator.api import request_data_from_server, mark_as_processed
from echo.utils import download_to_cache


async def forward(self):
    """
    The forward function is called by the validator every time step.

    It is responsible for querying the network and scoring the responses.

    Args:
        self (:obj:`bittensor.neuron.Neuron`): The neuron object which contains all the necessary state for the validator.

    """
    # Request Data to the server
    data_to_execute = request_data_from_server(self.server_config)
    if not data_to_execute:
        bt.logging.error("No Task to execute, waiting for new task...")
        time.sleep(60)
        return
    
    # Check the current available miners and randomly select a subset of miners to query
    all_miner_uids = get_all_miner_uids(self)
    bt.logging.info(f"All miner uids: {all_miner_uids}")
    
    responses = await self.dendrite.forward(
        axons=[self.metagraph.axons[uid] for uid in all_miner_uids],
        synapse=HelloWorld(),
    )
    active_miners = [uid for idx, uid in enumerate(all_miner_uids) if getattr(responses[idx], 'version', None) is not None]
    if len(active_miners) == 0:
        bt.logging.error("No active miners available, waiting for new active miners...")
        time.sleep(60)
        return
    bt.logging.info(f"Active miners: {active_miners}, count: {len(active_miners)}")

    inactive_miners = [uid for idx, uid in enumerate(all_miner_uids) if responses[idx] is None]
    if inactive_miners:
        bt.logging.info(f"Setting scores to 0 for inactive miners: {inactive_miners}")
        self.set_scores(np.zeros(len(inactive_miners)), inactive_miners)

    selected_miners = get_random_uids(self, k=self.config.neuron.sample_size, among_uids=active_miners)
    bt.logging.info(f"Selected miners: {selected_miners}, count: {len(selected_miners)}")
    
    # Log miner activity to wandb
    if self.wandb is not None:
        try:
            self.wandb.log({
                "miners/total_checked": len(all_miner_uids),
                "miners/active_count": len(active_miners),
                "miners/inactive_count": len(inactive_miners),
                "miners/selected_count": len(selected_miners),
                "miners/active_ratio": len(active_miners) / len(all_miner_uids) if len(all_miner_uids) > 0 else 0.0,
            }, step=self.step)
        except Exception as e:
            bt.logging.warning(f"Failed to log miner activity to wandb: {e}")

    # Forward the voice clone task to the selected miners
    bt.logging.info(f"Forwarding voice clone task to selected miners: {selected_miners}")
    bt.logging.info(f"Data to execute: {data_to_execute}")

    voice_url = str(data_to_execute["voiceUrl"])
    transcript_url = str(data_to_execute["transcriptUrl"])
    task_id = str(data_to_execute["id"])
    timeout = int(data_to_execute["timeout"])
    responses = await self.dendrite.forward(
        axons=[self.metagraph.axons[uid] for uid in selected_miners],
        synapse=CloneVoice(
            voice_url=voice_url,
            transcript_url=transcript_url,
            task_id=task_id
        ),
        timeout=timeout,
    )
    
    # Log response statistics to wandb
    if self.wandb is not None:
        try:
            valid_responses = [r for r in responses if r is not None and hasattr(r, 'result_url') and r.result_url is not None]
            response_times = [r.axon.process_time for r in valid_responses if hasattr(r, 'axon') and hasattr(r.axon, 'process_time')]
            log_dict = {
                "responses/valid_count": len(valid_responses),
                "responses/total_count": len(responses),
                "responses/valid_ratio": len(valid_responses) / len(responses) if len(responses) > 0 else 0.0,
            }
            if response_times:
                log_dict["responses/mean_process_time"] = float(np.mean(response_times))
                log_dict["responses/max_process_time"] = float(np.max(response_times))
                log_dict["responses/min_process_time"] = float(np.min(response_times))
            self.wandb.log(log_dict, step=self.step)
        except Exception as e:
            bt.logging.warning(f"Failed to log response stats to wandb: {e}")

    # Adjust the scores based on responses from miners
    original_voice_path = await download_to_cache(voice_url)
    transcript_path = await download_to_cache(transcript_url)

    if not original_voice_path or not transcript_path:
        bt.logging.error(f"Failed to download original voice or transcript")
        time.sleep(60)
        return

    # Read transcript asynchronously in a threadpool for large files
    loop = asyncio.get_running_loop()
    def read_transcript():
        with open(transcript_path, "r") as f:
            return f.read().strip()
    transcript = await loop.run_in_executor(None, read_transcript)

    rewards = await get_rewards(self, original_voice_path=original_voice_path, transcript=transcript, timeout=timeout, responses=responses, uids=selected_miners)

    bt.logging.info(f"Scored responses: {rewards}")
    # Update the scores based on the rewards. You may want to define your own update_scores function for custom behavior.
    self.update_scores(rewards, selected_miners)

    # Mark as processed the data that has been executed
    mark_as_processed(self.server_config, data_to_execute["id"])

    time.sleep(12)