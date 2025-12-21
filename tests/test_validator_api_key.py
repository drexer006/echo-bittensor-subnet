# The MIT License (MIT)
# Copyright © 2025 EchoIC Labs

# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

"""
Test validator API key by making actual request to the server.

This test verifies that the ECHO_API_KEY in .env is valid by attempting
to make a request to the server using the request_data_from_server function.
"""

import os
import pytest
from pathlib import Path
from dotenv import load_dotenv
from echo.configs.server import ServerConfig
from echo.validator.api import request_data_from_server


def test_validator_api_key_valid():
    """Test that the API key is valid by making a request to the server."""
    # Load .env file
    env_path = Path(__file__).parent.parent / ".env"
    if not env_path.exists():
        pytest.skip(".env file not found. Skipping API key test.")
    
    load_dotenv(env_path)
    
    # Create server config
    server_config = ServerConfig()
    
    # Check that API key is not the default placeholder
    if server_config.api_key == "YOUR_API_KEY" or not server_config.api_key:
        pytest.fail(
            "ECHO_API_KEY is not set in .env file or is still the default placeholder. "
            "Please set a valid API key from https://echo-ic.com"
        )
    
    # Try to make a request to the server
    try:
        # Attempt to request data from the server
        # This will raise an exception if the API key is invalid
        response = request_data_from_server(server_config, timeout=10)
        
        # If we get here, the API key is valid
        assert response is not None, "Server response should not be None"
        
    except Exception as e:
        # Check if it's an authentication error (401 Unauthorized)
        if hasattr(e, 'response') and e.response.status_code == 401:
            pytest.fail(
                f"API key is invalid or unauthorized. Server returned 401 Unauthorized. "
                f"Please verify your ECHO_API_KEY in .env file. Error: {e}"
            )
        elif "timeout" in str(e).lower() or "timed out" in str(e).lower():
            pytest.fail(
                f"Request to server timed out. Please check your network connection "
                f"and that the server URL is correct: {server_config.url}. Error: {e}"
            )
        else:
            # Re-raise other exceptions (connection errors, etc.)
            pytest.fail(
                f"Failed to connect to server or request failed. "
                f"Please verify your API key and server URL. Error: {e}"
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
