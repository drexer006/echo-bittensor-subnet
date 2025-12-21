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
import bittensor as bt

from echo.protocol import HelloWorld, CloneVoice
from echo.validator.reward import get_rewards
from echo.utils.uids import get_random_uids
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
    if data_to_execute is None:
        bt.logging.error("No Task to execute, waiting for new task...")
        time.sleep(60)
        return

    # Check the current available miners and randomly select a subset of miners to query
    all_miner_uids = get_random_uids(self, k=self.metagraph.n.item())
    responses = await self.dendrite.forward(
        axons=[self.metagraph.axons[uid] for uid in all_miner_uids],
        synapse=HelloWorld(),
    )
    active_miners = [uid for uid in all_miner_uids if responses[uid] is not None]
    if len(active_miners) == 0:
        bt.logging.error("No active miners available, waiting for new active miners...")
        time.sleep(60)
        return
    bt.logging.info(f"Active miners: {active_miners}, count: {len(active_miners)}")

    inactive_miners = [uid for uid in all_miner_uids if responses[uid] is None]
    if inactive_miners:
        bt.logging.info(f"Setting scores to 0 for inactive miners: {inactive_miners}")
        self.set_scores(np.zeros(len(inactive_miners)), inactive_miners)

    selected_miners = get_random_uids(self, k=self.server_config.sample_size, among_uids=active_miners)
    bt.logging.info(f"Selected miners: {selected_miners}, count: {len(selected_miners)}")

    # Forward the voice clone task to the selected miners
    bt.logging.info(f"Forwarding voice clone task to selected miners: {selected_miners}")
    responses = await self.dendrite.forward(
        axons=[self.metagraph.axons[uid] for uid in selected_miners],
        synapse=CloneVoice(
            voice_url=data_to_execute["voice_url"],
            transcript_url=data_to_execute["transcript_url"],
            timeout=data_to_execute["timeout"],
        ),
    )
    bt.logging.info(f"Received responses: {responses}")

    # Adjust the scores based on responses from miners
    original_voice_path = await download_to_cache(data_to_execute["voice_url"])
    transcript_path = await download_to_cache(data_to_execute["transcript_url"])

    # Read transcript asynchronously in a threadpool for large files
    loop = asyncio.get_running_loop()
    def read_transcript():
        with open(transcript_path, "r") as f:
            return f.read().strip()
    transcript = await loop.run_in_executor(None, read_transcript)

    rewards = await get_rewards(self, original_voice_path=original_voice_path, transcript=transcript, responses=responses, uids=selected_miners)

    bt.logging.info(f"Scored responses: {rewards}")
    # Update the scores based on the rewards. You may want to define your own update_scores function for custom behavior.
    self.update_scores(rewards, selected_miners)

    # Mark as processed the data that has been executed
    mark_as_processed(self.server_config, data_to_execute["id"])