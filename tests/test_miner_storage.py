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
Test miner storage configuration by attempting to write to storage.

This test verifies that the storage credentials in .env are valid by attempting
to upload a test file to the configured storage bucket.
"""

import os
import tempfile
import pytest
import asyncio
from pathlib import Path
from dotenv import load_dotenv
from echo.utils import storage_client


def test_miner_storage_write():
    """Test that storage credentials are valid by writing a test file."""
    # Load .env file
    env_path = Path(__file__).parent.parent / ".env"
    if not env_path.exists():
        pytest.skip(".env file not found. Skipping storage test.")
    
    load_dotenv(env_path)
    
    # Check that storage config is not using default placeholders
    access_key = os.getenv("BUCKET_ACCESS_KEY", "")
    secret_key = os.getenv("BUCKET_SECRET_KEY", "")
    
    if access_key == "YOUR_ACCESS_KEY" or secret_key == "YOUR_SECRET_KEY":
        pytest.fail(
            "Storage credentials are not set in .env file or are still default placeholders. "
            "Please set BUCKET_ACCESS_KEY, BUCKET_SECRET_KEY, BUCKET_ENDPOINT, BUCKET_NAME, and BUCKET_TYPE"
        )
    
    # Create a temporary test file
    test_content = b"EchoIC storage test file - can be deleted"
    test_object_name = "echoic_test/test_file.txt"
    
    async def test_upload():
        try:
            # Create temporary file
            with tempfile.NamedTemporaryFile(delete=False, mode='wb') as tmp_file:
                tmp_file.write(test_content)
                tmp_file_path = tmp_file.name
            
            try:
                # Attempt to upload the test file
                # Note: upload_file signature is upload_file(object_name, file_path)
                await storage_client.upload_file(test_object_name, tmp_file_path)
                
                # If upload succeeds, try to delete the test file
                try:
                    await storage_client.delete_file(test_object_name)
                except Exception as delete_error:
                    # Log warning but don't fail the test if cleanup fails
                    print(f"Warning: Could not delete test file from storage: {delete_error}")
                    print(f"Please manually delete the test file: {test_object_name}")
                
                # Test passed - credentials are valid
                return True
                
            finally:
                # Clean up local temp file
                if os.path.exists(tmp_file_path):
                    os.remove(tmp_file_path)
                    
        except Exception as e:
            error_msg = str(e).lower()
            
            # Check for authentication/authorization errors
            if "access denied" in error_msg or "forbidden" in error_msg or "unauthorized" in error_msg:
                pytest.fail(
                    f"Storage credentials are invalid or insufficient permissions. "
                    f"Please verify BUCKET_ACCESS_KEY, BUCKET_SECRET_KEY, and bucket permissions. Error: {e}"
                )
            elif "bucket" in error_msg and ("not found" in error_msg or "does not exist" in error_msg):
                pytest.fail(
                    f"Storage bucket does not exist or is not accessible. "
                    f"Please verify BUCKET_NAME and BUCKET_ENDPOINT. Error: {e}"
                )
            elif "connection" in error_msg or "timeout" in error_msg:
                pytest.fail(
                    f"Could not connect to storage endpoint. "
                    f"Please verify BUCKET_ENDPOINT and network connectivity. Error: {e}"
                )
            else:
                pytest.fail(
                    f"Failed to write to storage. Please verify all storage configuration. Error: {e}"
                )
    
    # Run the async test
    result = asyncio.run(test_upload())
    assert result is True, "Storage write test should succeed"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
