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

import bittensor as bt
from typing import Optional

class HelloWorld(bt.Synapse):
    """
    Validators can use this protocol to request miners to perform a hello world operation, 
    miners will then perform the operation and return the result to the validator.
    
    Args:
        version: The version of the hello world operation.
    """

    version: Optional[str] = None

class CloneVoice(bt.Synapse):
    """
    Validators can use this protocol to request miners to clone a voice, 
    miners will then clone the voice and return the result to the validator.
    
    Args:
        voice_url: The URL of the voice to clone.
        transcript_url: The URL of the transcript to clone.
        result_url: The URL of the cloned voice.
        timeout: The timeout for the clone voice task.
    """

    voice_url: Optional[str] = None
    transcript_url: Optional[str] = None
    result_url: Optional[str] = None
    timeout: Optional[int] = None

class ScoreThresholds(bt.Synapse):
    """
    Protocol synapse for holding minimum allowed score thresholds for miners.

    Abbreviations:
        min_overall: Minimum allowed overall score.
        min_textacc: Minimum allowed text accuracy score.
        min_similarity: Minimum allowed voice similarity score.
        min_intonation: Minimum allowed intonation score.
        min_quality: Minimum allowed audio quality score.
    """

    min_overall: Optional[float] = 0.8
    min_textacc: Optional[float] = 0.8
    min_similarity: Optional[float] = 0.8
    min_intonation: Optional[float] = 0.75
    min_quality: Optional[float] = 0.85

