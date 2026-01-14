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

import requests
import bittensor as bt
from echo.configs import ServerConfig

def request_data_from_server(server_config: ServerConfig, params: dict = None, timeout: int = 10):
    """
    Makes a GET request to the given server URL with the specified API key.

    Args:
        server_config (ServerConfig): The server configuration.
        params (dict, optional): Query parameters to include in the request.
        timeout (int, optional): Timeout value for the request in seconds.

    Returns:
        dict: The server's JSON response.

    Raises:
        requests.HTTPError: If the HTTP request returned an unsuccessful status code.
    """
    try:
        headers = {
            "Authorization": f"Bearer {server_config.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json"
        }
        response = requests.get(f"{server_config.url}.list", headers=headers, params=params, timeout=timeout)
        response.raise_for_status()
        response_json = response.json()

        if "result" in response_json:
            data_list = response_json["result"]["data"]["json"]
        else:
            data_list = response_json
        data_list = list(data_list)

        return data_list[0] if data_list else None
    except Exception as e:
        bt.logging.error(f"Server connection failed!")
        return None

def mark_as_processed(server_config: ServerConfig, data_id: str):
    """
    Marks a data as processed by the server.

    Args:
        server_config (ServerConfig): The server configuration.
        data_id (str): The ID of the data to mark as processed.
    """
    try:
        headers = {
            "Authorization": f"Bearer {server_config.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json"
        }
        payload = {
            "json": {
                "id": data_id,
                "status": "completed",
            }
        }
        response = requests.post(f"{server_config.url}.updateStatus", headers=headers, json=payload)
        response.raise_for_status()
        response_json = response.json()
        bt.logging.info(f"Updated status to completed for data {data_id}")
        return True
    except Exception as e:
        bt.logging.error(f"Server connection failed! {e}")
        return False
