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
import typing
import bittensor as bt
import echo
from echo.base.miner import BaseMinerNeuron
from typing import overload, Union, Tuple
from echo.utils import download_to_cache
from echo.protocol import HelloWorld, CloneVoice

class Miner(BaseMinerNeuron):
    """
    EchoIC Labs miner neuron class.
    """

    def __init__(self, config=None):
        super(Miner, self).__init__(config=config)

    # Forward functions

    async def forward_hello_world(
        self, synapse: HelloWorld
    ) -> HelloWorld:
        """
        Processes the incoming synapse by performing a hello world operation and returning the synapse.
        """

        synapse.version = self.spec_version

        return synapse

    async def forward_clone_voice(
        self, synapse: CloneVoice
    ) -> CloneVoice:
        """
        Processes the incoming synapse by performing a clone voice operation and returning the result to the validator.
        """
        start_time = time.time()

        # Download the task data from TASK URL
        original_voice_path = await download_to_cache(synapse.voice_url)
        if not original_voice_path:
            return synapse
        
        transcript_path = await download_to_cache(synapse.transcript_url)
        if not transcript_path:
            return synapse

        # Process the voice and transcript, and clone the voice
        synapse.result_url = await self.voice_cloning_pipeline.run_pipeline(original_voice_path, transcript_path, timeout=synapse.timeout)

        end_time = time.time()
        bt.logging.info(f"Total time taken: {end_time - start_time} seconds")

        return synapse

    # Blacklist functions

    async def blacklist_hello_world(
        self, synapse: HelloWorld
    ) -> Tuple[bool, str]:
        return False, "Hotkey recognized!"

    async def blacklist_clone_voice(
        self, synapse: CloneVoice
    ) -> Tuple[bool, str]:
        """
        Determines whether a request should be blacklisted based on the hotkey status.
        """
        
        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            bt.logging.warning(
                "Received a request without a dendrite or hotkey."
            )
            return True, "Missing dendrite or hotkey"

        # Check if the hotkey is registered first (before calling .index())
        if (
            not self.config.blacklist.allow_non_registered
            and synapse.dendrite.hotkey not in self.metagraph.hotkeys
        ):
            # Ignore requests from un-registered entities.
            bt.logging.trace(
                f"Blacklisting un-registered hotkey {synapse.dendrite.hotkey}"
            )
            return True, "Unrecognized hotkey"

        # Now safe to get the uid since we've checked the hotkey exists
        uid = self.metagraph.hotkeys.index(synapse.dendrite.hotkey)
        # Check if the hotkey is team's hotkey
        if uid == 1:
            return False, "Hotkey recognized!"

        if self.config.blacklist.force_validator_permit:
            # If the config is set to force validator permit, then we should only allow requests from validators.
            if not self.metagraph.validator_permit[uid]:
                bt.logging.warning(
                    f"Blacklisting a request from non-validator hotkey {synapse.dendrite.hotkey}"
                )
                return True, "Non-validator hotkey"
        
        if self.metagraph.S[uid] < self.config.neuron.vpermit_tao_limit:
            # Filter validator permit with stake.
            bt.logging.warning(
                f"Blacklisting a request from non-validator hotkey {synapse.dendrite.hotkey}"
            )
            return True, "Non-validator hotkey"

        bt.logging.trace(
            f"Not Blacklisting recognized hotkey {synapse.dendrite.hotkey}"
        )
        return False, "Hotkey recognized!"

    # Priority functions

    async def priority_hello_world(
        self, synapse: HelloWorld
    ) -> float:
        return 1.0
    
    async def priority_clone_voice(
        self, synapse: CloneVoice
    ) -> float:
        """
        Assigns a priority to requests based on the stake of the requesting entity.
        """

        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            bt.logging.warning(
                "Received a request without a dendrite or hotkey."
            )
            return 0.0

        # Check if hotkey exists before calling .index()
        if synapse.dendrite.hotkey not in self.metagraph.hotkeys:
            bt.logging.trace(
                f"Hotkey {synapse.dendrite.hotkey} not found in metagraph, returning 0.0 priority"
            )
            return 0.0

        caller_uid = self.metagraph.hotkeys.index(
            synapse.dendrite.hotkey
        )  # Get the caller index.
        priority = float(
            self.metagraph.S[caller_uid]
        )  # Return the stake as the priority.
        bt.logging.trace(
            f"Prioritizing {synapse.dendrite.hotkey} with value: {priority}"
        )
        return priority

# This is the main function, which runs the miner.
if __name__ == "__main__":
    with Miner() as miner:
        while True:
            bt.logging.info(f"Miner running... {time.time()}")
            time.sleep(60)
