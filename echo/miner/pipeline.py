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
import sys
import argparse
import json
import bittensor as bt
from pathlib import Path
from datetime import datetime

from echo.utils import storage_client

# Import voice cloning modules
from .voice_cloner_xtts import XTTSVoiceCloner
from .voice_cloner_bark import BarkVoiceCloner
from .voice_cloner_tortoise import TortoiseVoiceCloner
from .voice_cloner_rvc import RVCVoiceCloner

import multiprocessing
import threading
import traceback
import uuid
import asyncio

class VoiceCloningPipeline:
    def __init__(self, output_dir="outputs", device=None, method="xtts"):
        """
        Initialize the voice cloning pipeline.

        Args:
            output_dir: Directory to save outputs
            device: Device to use ('cuda', 'cpu', or None for auto)
            method: Which cloning method to use ("xtts", "bark", "tortoise", "rvc")
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.device = device
        self.cloners = {}
        self.method = method.lower()

        # Initialize the selected cloner
        self._initialize_cloner()
    
    def _initialize_cloner(self):
        """Initialize the selected voice cloning method."""

        bt.logging.info(f"Initializing voice cloning method '{self.method}'...")
        if self.method == "xtts":
            try:
                self.cloners["xtts"] = XTTSVoiceCloner(device=self.device)
                bt.logging.success("✓ XTTS initialized")
            except Exception as e:
                bt.logging.error(f"✗ XTTS failed to initialize: {str(e)}")
        elif self.method == "bark":
            try:
                self.cloners["bark"] = BarkVoiceCloner(device=self.device)
                bt.logging.success("✓ Bark initialized")
            except Exception as e:
                bt.logging.error(f"✗ Bark failed to initialize: {str(e)}")
        elif self.method == "tortoise":
            try:
                self.cloners["tortoise"] = TortoiseVoiceCloner(device=self.device)
                bt.logging.success("✓ Tortoise initialized")
            except Exception as e:
                bt.logging.error(f"✗ Tortoise failed to initialize: {str(e)}")
        elif self.method == "rvc":
            try:
                self.cloners["rvc"] = RVCVoiceCloner(device=self.device)
                bt.logging.success("✓ RVC initialized")
            except Exception as e:
                bt.logging.error(f"✗ RVC failed to initialize: {str(e)}")
        else:
            bt.logging.error(f"Unknown method '{self.method}'. Valid methods are: xtts, bark, tortoise, rvc.")
            raise ValueError(f"Unknown method '{self.method}'")

        bt.logging.info(f"Initialized method(s): {list(self.cloners.keys())}\n")

    async def clone_with_method(self, reference_audio_path: str, text: str, timeout: int = None):
        """
        Clone voice using the selected method.

        Args:
            reference_audio_path: Path to reference audio file
            text: Text to synthesize in English
            timeout: Timeout in seconds for the cloning

        Returns:
            Output file path of the synthesized voice or None on error/timeout
        """
        method_name = self.method
        if method_name not in self.cloners:
            bt.logging.error(f"Cloner '{method_name}' has not been initialized.")
            return None
        
        cloner = self.cloners[method_name]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = self.output_dir / f"{method_name}_{timestamp}.wav"

        def sync_clone():
            try:
                return cloner.clone_voice(
                    reference_audio_path,
                    text,
                    str(output_path)
                )
            except Exception as e:
                bt.logging.error(f"Error cloning voice with '{method_name}': {str(e)}")
                bt.logging.debug(traceback.format_exc())
                return None

        if timeout is None:
            # Standard (sync-like) async execution in thread executor
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, sync_clone)
        else:
            try:
                loop = asyncio.get_running_loop()
                return await asyncio.wait_for(loop.run_in_executor(None, sync_clone), timeout=timeout)
            except asyncio.TimeoutError:
                bt.logging.error(f"Timeout reached: cloning with '{method_name}' exceeded {timeout} seconds, upgrade your hardware to continue cloning faster.")
                return None
            except Exception as e:
                bt.logging.error(f"Error cloning voice with '{method_name}': {str(e)}")
                return None

    async def run_pipeline(self, reference_voice_path: str, transcript_path: str, timeout: int):
        """
        Run the voice cloning pipeline.

        Args:
            reference_voice_path: Path to the reference voice
            transcript_path: Path to the transcript
            timeout: Timeout for the voice cloning (in seconds)

        Returns:
            URL of the cloned voice
        """
        # Read transcript asynchronously in a threadpool for large files
        loop = asyncio.get_running_loop()
        def read_transcript():
            with open(transcript_path, "r") as f:
                return f.read().strip()
        text = await loop.run_in_executor(None, read_transcript)
        
        # Clone the voice using the selected method and apply timeout
        bt.logging.info(f"Cloning voice with '{self.method}'...")
        cloned_voice_path = await self.clone_with_method(reference_voice_path, text, timeout=timeout)
        if not cloned_voice_path:
            return None
        bt.logging.success(f"Voice cloned successfully: {cloned_voice_path}")
        
        # Upload to storage (blocking, so run in thread to avoid blocking event loop)
        async def upload_and_get_url():
            try:
                object_name = str(uuid.uuid4())
                await storage_client.upload_file(object_name, cloned_voice_path)
                return await storage_client.get_presigned_url(object_name)
            except Exception as e:
                bt.logging.error(f"Error uploading voice to storage: {str(e)}")
                return None

        return await upload_and_get_url()
