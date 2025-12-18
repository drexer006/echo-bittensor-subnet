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
import bittensor as bt

from echo.protocol import HelloWorld, CloneVoice
from echo.validator.reward import get_rewards
from echo.utils.uids import get_random_uids
from echo.validator.api import request_data_from_server


async def forward(self):
    """
    The forward function is called by the validator every time step.

    It is responsible for querying the network and scoring the responses.

    Args:
        self (:obj:`bittensor.neuron.Neuron`): The neuron object which contains all the necessary state for the validator.

    """
    # Request Data to the server
    responses = request_data_from_server(self.server_config)
    if responses is None:
        bt.logging.error("No Task to execute, waiting for new task...")
        time.sleep(60)
        return

    # Check the current available miners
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

    selected_miners = get_random_uids(self, k=self.config.neuron.sample_size, among_uids=active_miners)
    bt.logging.info(f"Selected miners: {selected_miners}, count: {len(selected_miners)}")