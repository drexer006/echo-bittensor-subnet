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

from minio import Minio
import os
import tempfile
import requests
import shutil
import asyncio
import datetime
import boto3
import functools
import bittensor as bt
from botocore.exceptions import ClientError
from botocore.client import Config
from botocore.config import Config as BotoConfig
from concurrent.futures import ThreadPoolExecutor
from echo.settings import SETTINGS

CACHE_DIR = os.path.join(tempfile.gettempdir(), "echo_download_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

async def download_to_cache(url, max_workers=3):
    """
    Asynchronously downloads the file from the given URL to the cache directory and returns the local file path.
    Designed for large files such as audio and text.
    """
    filename = os.path.basename(url.split("?")[0]) or next(tempfile._get_candidate_names())
    local_path = os.path.join(CACHE_DIR, filename)

    # Avoid re-downloading if file exists
    if os.path.isfile(local_path):
        return local_path

    # Define the sync download function
    def _sync_download():
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(local_path, "wb") as f:
                    shutil.copyfileobj(r.raw, f, length=16*1024)  # Use a chunk size for large files
            bt.logging.success(f"Successfully downloaded {url} to {local_path}")
            return local_path
        except Exception as e:
            if os.path.exists(local_path):
                os.remove(local_path)
            bt.logging.error(f"Error downloading {url}: {e}")
            return None

    loop = asyncio.get_running_loop()
    # Use a threadpool for blocking I/O
    return await loop.run_in_executor(None, _sync_download)
    
def remove_cached_file(local_path):
    """
    Removes the specified file from the cache directory.
    """
    # Ensure we're not deleting files outside the cache directory for safety
    abs_path = os.path.abspath(local_path)
    try:
        if not abs_path.startswith(os.path.abspath(CACHE_DIR) + os.sep):
            bt.logging.error(f"Can only remove files within the cache directory.")
            return False
        if os.path.exists(abs_path):
            os.remove(abs_path)
            bt.logging.success(f"Successfully removed {local_path} from cache")
            return True
    except Exception as e:
        bt.logging.error(f"Error removing {local_path} from cache: {e}")
        return False

class BackblazeClient:
    """
    Client for interacting with Backblaze B2 storage service.
    """
    def __init__(self, endpoint, access_key, secret_key, bucket_name, secure=True, region="us-east-1"):
        """
        Initialize the Backblaze client.
        
        Args:
            endpoint (str): Backblaze B2 endpoint
            access_key (str): Access key for authentication
            secret_key (str): Secret key for authentication
            bucket_name (str): Name of the bucket to use
            secure (bool): Whether to use HTTPS (True) or HTTP (False)
            region (str): Region for the Backblaze B2 service
        """
        self.endpoint = endpoint
        self.bucket_name = bucket_name
        self.client = Minio(
            endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=secure,
            region=region,
        )
        self.executor = ThreadPoolExecutor()

    async def upload_file(self, object_name, file_path):
        """
        Upload a file to Backblaze B2 storage.
        
        Args:
            object_name (str): Name to give the object in storage
            file_path (str): Path to the file to upload
            
        Returns:
            bool: True if the file was uploaded, False otherwise
        """
        bt.logging.info(f"Attempting to upload {object_name} to {self.bucket_name}")
        try:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(self.executor, self.client.fput_object, self.bucket_name, object_name, file_path)
            bt.logging.success(f"Successfully uploaded!")
            return True
        except Exception as e:
            bt.logging.error(f"There was an issue with uploading: {e}")
            return False

    async def download_file(self, object_name, file_path):
        """
        Download a file from Backblaze B2 storage.
        
        Args:
            object_name (str): Name of the object in storage
            file_path (str): Path where to save the downloaded file
            
        Returns:
            bool: True if the file was downloaded, False otherwise
        """
        loop = asyncio.get_running_loop()
        bt.logging.info(f"Attempting to download {object_name} from {self.bucket_name} to {file_path}")
        try:
            await loop.run_in_executor(self.executor, self.client.fget_object, self.bucket_name, object_name, file_path)
            bt.logging.success(f"Successfully downloaded!")
            return True
        except Exception as e:
            bt.logging.error(f"There was an issue with downloading: {e}")
            return False

    async def delete_file(self, object_name):
        """
        Delete a file from Backblaze B2 storage.
        
        Args:
            object_name (str): Name of the object to delete
            
        Returns:
            bool: True if the file was deleted, False otherwise
        """
        loop = asyncio.get_running_loop()
        bt.logging.info(f"Attempting to delete file: {object_name}")
        try:
            await loop.run_in_executor(self.executor, self.client.remove_object, self.bucket_name, object_name)
            bt.logging.success(f"Successfully deleted!")
            return True
        except Exception as e:
            bt.logging.error(f"There was an issue with deleting: {e}")
            return False

    async def list_objects(self, prefix=None, recursive=True):
        """
        List objects in Backblaze B2 storage.
        
        Args:
            prefix (str): Prefix to filter objects
            recursive (bool): Whether to list recursively
            
        Returns:
            list: List of objects
        """
        bt.logging.info(f"Listing objects in bucket: {self.bucket_name}")
        try:
            objects = await loop.run_in_executor(self.executor, self.client.list_objects, self.bucket_name, prefix, recursive)
            bt.logging.success(f"Successfully listed objects!")
            return objects
        except Exception as e:
            bt.logging.error(f"There was an issue with listing objects: {e}")
            return []

    async def ensure_bucket_exists(self):
        """
        Ensure that the bucket exists in Backblaze B2 storage.
        
        Returns:
            bool: True if the bucket exists, False otherwise
        """
        bt.logging.info(f"Ensuring that bucket {self.bucket_name} exists...")
        loop = asyncio.get_running_loop()
        try:
            exists = await loop.run_in_executor(self.executor, self.client.bucket_exists, self.bucket_name)
            if not exists:
                await loop.run_in_executor(self.executor, self.client.make_bucket, self.bucket_name)
                bt.logging.success(f"Successfully created bucket {self.bucket_name}!")
            else:
                bt.logging.success(f"Bucket {self.bucket_name} already exists!")
            return True
        except Exception as e:
            bt.logging.error(f"There was an issue with ensuring that the bucket exists: {e}")
            return False

    async def set_bucket_public_policy(self):
        """
        Set the public policy for the bucket.
        
        Returns:
            bool: True if the public policy was set, False otherwise
        """
        bt.logging.info(f"Setting public policy for bucket {self.bucket_name}...")
        policy = {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Effect": "Allow",
                    "Principal": "*",
                    "Action": "s3:GetObject",
                    "Resource": f"arn:aws:s3:::{self.bucket_name}/*"
                }
            ]
        }
        
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(self.executor, self.client.set_bucket_policy, self.bucket_name, policy)
            bt.logging.success(f"Successfully set public policy!")
            return True
        except Exception as e:
            bt.logging.error(f"There was an issue with setting the public policy: {e}")
            return False

    async def delete_all_items(self):
        """
        Delete all items in the bucket.
        
        Returns:
            bool: True if the items were deleted, False otherwise
        """
        bt.logging.info(f"Deleting all items in bucket {self.bucket_name}...")
        try:
            objects = await self.list_objects()
            if not objects:
                bt.logging.info(f"No objects to delete in bucket {self.bucket_name}.")
                return True
            count = 0
            for obj in objects:
                await self.delete_file(obj.object_name)
                count += 1
            bt.logging.success(f"Successfully deleted all {count} objects in bucket {self.bucket_name}!")
            return True
        except Exception as e:
            bt.logging.error(f"There was an issue with deleting all items in bucket {self.bucket_name}: {e}")
            return False

    async def get_presigned_url(self, object_name, expires=604800):
        """
        Get a presigned URL for an object.
        
        Args:
            object_name (str): Name of the object
            expires (int): Number of seconds until the URL expires
        
        Returns:
            str: The presigned URL
        """
        bt.logging.info(f"Getting presigned URL for object {object_name} in bucket {self.bucket_name}...")
        expires_duration = datetime.timedelta(seconds=expires)
        func = self.client.presigned_get_object
        args = (self.bucket_name, object_name, expires_duration)
        loop = asyncio.get_running_loop()
        try:
            url = await loop.run_in_executor(self.executor, func, *args)
            bt.logging.success(f"Successfully got presigned URL!")
            return url
        except Exception as e:
            bt.logging.error(f"There was an issue with getting the presigned URL: {e}")
            return None

    def __del__(self):
        """
        Delete the client.
        """
        bt.logging.info(f"Deleting client...")
        try:
            if hasattr(self, 'executor') and self.executor:
                self.executor.shutdown(wait=False)
            bt.logging.success(f"Successfully deleted client!")
        except (TypeError, AttributeError, RuntimeError):
            bt.logging.error(f"There was an issue with deleting the client!")
            pass

class AmazonS3Client:
    def __init__(self, endpoint, access_key, secret_key, bucket_name, secure=True, region="eu-west-1"):
        """
        Initialize the Amazon S3 client.
        
        Args:
            endpoint (str): Amazon S3 endpoint
            access_key (str): Access key for authentication
            secret_key (str): Secret key for authentication
            bucket_name (str): Name of the bucket to use
            secure (bool): Whether to use HTTPS (True) or HTTP (False)
            region (str): Region for the Amazon S3 service
        """
        self.endpoint = endpoint
        self.bucket_name = bucket_name
        self.client = boto3.client(
            "s3",
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            endpoint_url=endpoint,
            region_name=region,
            config=BotoConfig(
                signature_version="s3v4",
                s3={"addressing_style": "virtual"}  # avoid path-style pitfalls
            ),
        )
        self.executor = ThreadPoolExecutor()

    async def upload_file(self, object_name, file_path):
        """
        Upload a file to Amazon S3 storage.
        
        Args:
            object_name (str): Name to give the object in storage
            file_path (str): Path to the file to upload
            
        Returns:
            bool: True if the file was uploaded, False otherwise
        """
        bt.logging.info(f"Attempting to upload {object_name} to {self.bucket_name}")
        try:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(self.executor, self.client.upload_file, file_path, self.bucket_name, object_name)
            bt.logging.success(f"Successfully uploaded!")
            return True
        except Exception as e:
            bt.logging.error(f"There was an issue with uploading: {e}")
            return False

    async def download_file(self, object_name, file_path):
        """
        Download a file from Amazon S3 storage.
        
        Args:
            object_name (str): Name of the object in storage
            file_path (str): Path where to save the downloaded file
            
        Returns:
            bool: True if the file was downloaded, False otherwise
        """
        bt.logging.info(f"Attempting to download {object_name} from {self.bucket_name} to {file_path}")
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(self.executor, self.client.download_file, self.bucket_name, object_name, file_path)
            bt.logging.success(f"Successfully downloaded!")
            return True
        except Exception as e:
            bt.logging.error(f"There was an issue with downloading: {e}")
            return False

    async def delete_file(self, object_name):
        """
        Delete a file from Amazon S3 storage.
        
        Args:
            object_name (str): Name of the object to delete
            
        Returns:
            bool: True if the file was deleted, False otherwise
        """
        bt.logging.info(f"Attempting to delete file: {object_name}")
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(self.executor, self.client.delete_object, self.bucket_name, object_name)
            bt.logging.success(f"Successfully deleted!")
            return True
        except Exception as e:
            bt.logging.error(f"There was an issue with deleting: {e}")
            return False

    async def list_objects(self, prefix=None, recursive=True):
        """
        List objects in Amazon S3 storage.
        
        Args:
            prefix (str): Prefix to filter objects
            recursive (bool): Whether to list recursively
            
        Returns:
            list: List of objects
        """
        bt.logging.info(f"Listing objects in bucket: {self.bucket_name}")
        try:
            objects = await loop.run_in_executor(self.executor, self.client.list_objects_v2, self.bucket_name, prefix, recursive)
            bt.logging.success(f"Successfully listed objects!")
            return objects
        except Exception as e:
            bt.logging.error(f"There was an issue with listing objects: {e}")
            return []

    async def ensure_bucket_exists(self):
        """
        Ensure that the bucket exists in Amazon S3 storage.
        
        Returns:
            bool: True if the bucket exists, False otherwise
        """
        bt.logging.info(f"Ensuring that bucket {self.bucket_name} exists...")
        loop = asyncio.get_running_loop()
        try:
            exists = await loop.run_in_executor(self.executor, self.client.head_bucket, self.bucket_name)
            if not exists:
                await loop.run_in_executor(self.executor, self.client.create_bucket, self.bucket_name)
                bt.logging.success(f"Successfully created bucket {self.bucket_name}!")
            else:
                bt.logging.success(f"Bucket {self.bucket_name} already exists!")
            return True
        except ClientError as e:
            error_code = e.response['Error']['Code']
            if error_code == '404':
                bt.logging.error(f"Bucket {self.bucket_name} does not exist!")
                return False
            raise
            bt.logging.error(f"There was an issue with ensuring that the bucket exists: {e}")
            return False

    async def set_bucket_public_policy(self):
        """Sets the bucket policy to allow public read access."""
        policy = {
            "Version": "2012-10-17",
            "Statement": [
                {   
                    "Effect": "Allow",
                    "Principal": "*",
                    "Action": "s3:GetObject",
                    "Resource": f"arn:aws:s3:::{self.bucket_name}/*"
                }
            ]
        }
        
        try:
            loop = asyncio.get_running_loop()
            import json
            policy_str = json.dumps(policy)
            await loop.run_in_executor(
                self.executor, 
                lambda: self.client.put_bucket_policy(
                    Bucket=self.bucket_name,
                    Policy=policy_str
                )
            )
            bt.logging.success(f"Successfully set public policy!")
            return True
        except Exception as e:
            bt.logging.error(f"There was an issue with setting the public policy: {e}")
            return False

    async def delete_all_items(self):
        """
        Delete all items in the bucket.
        
        Returns:
            bool: True if the items were deleted, False otherwise
        """
        bt.logging.info(f"Deleting all items in bucket {self.bucket_name}...")
        try:
            objects = await self.list_objects()
            if not objects:
                bt.logging.info(f"No objects to delete in bucket {self.bucket_name}.")
                return True
            count = 0
            for obj in objects:
                await self.delete_file(obj.object_name)
                count += 1
            bt.logging.success(f"Successfully deleted all {count} objects in bucket!")
            return True
        except Exception as e:
            bt.logging.error(f"There was an issue with deleting all items in bucket: {e}")
            return False

    async def get_presigned_url(self, object_name, expires=604800):
        """
        Get a presigned URL for an object.
        
        Args:
            object_name (str): Name of the object
            expires (int): Number of seconds until the URL expires
        
        Returns:
            str: The presigned URL
        """
        bt.logging.info(f"Getting presigned URL for object {object_name} in bucket {self.bucket_name}...")
        expires_duration = datetime.timedelta(seconds=expires)
        func = self.client.generate_presigned_url
        args = ('get_object', {'Bucket': self.bucket_name, 'Key': object_name}, expires_duration)
        loop = asyncio.get_running_loop()
        try:
            url = await loop.run_in_executor(self.executor, func, *args)
            bt.logging.success(f"Successfully got presigned URL!")
            return url
        except Exception as e:
            bt.logging.error(f"There was an issue with getting the presigned URL: {e}")
            return None

    def __del__(self):
        """
        Delete the client.
        """
        bt.logging.info(f"Deleting client...")
        try:
            if hasattr(self, 'executor') and self.executor:
                self.executor.shutdown(wait=False)
            bt.logging.success(f"Successfully deleted client!")
        except (TypeError, AttributeError, RuntimeError):
            bt.logging.error(f"There was an issue with deleting the client!")
            pass

class CloudflareR2Client:
    """
    Client for interacting with Cloudflare R2 storage service.
    """
    def __init__(self, endpoint, access_key, secret_key, bucket_name, secure=True, region="auto"):
        """
        Initialize the Cloudflare R2 client.
        
        Args:
            endpoint (str): Cloudflare R2 endpoint
            access_key (str): Access key for authentication
            secret_key (str): Secret key for authentication
            bucket_name (str): Name of the bucket to use
            secure (bool): Whether to use HTTPS (True) or HTTP (False)
            region (str): Region for the Cloudflare R2 service
        """
        self.endpoint = endpoint
        self.bucket_name = bucket_name
        
        self.client = boto3.client(
            's3',
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            endpoint_url=endpoint,
            region_name=region,
            config=Config(signature_version='s3v4')
        )
        self.executor = ThreadPoolExecutor()

    async def upload_file(self, object_name, file_path):
        """
        Upload a file to Cloudflare R2 storage.
        
        Args:
            object_name (str): Name to give the object in storage
            file_path (str): Path to the file to upload
            
        Returns:
            dict: Information about the uploaded object, including etag and version_id
        """
        bt.logging.info(f"Attempting to upload {object_name} to {self.bucket_name}")
        try:
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(self.executor, self.client.upload_file, file_path, self.bucket_name, object_name)
            bt.logging.success(f"Successfully uploaded!")
            return True
        except Exception as e:
            bt.logging.error(f"There was an issue with uploading: {e}")
            return False

    async def download_file(self, object_name, file_path):
        """
        Download a file from Cloudflare R2 storage.
        
        Args:
            object_name (str): Name of the object in storage
            file_path (str): Path where to save the downloaded file
            
        Returns:
            bool: True if the file was downloaded, False otherwise
        """
        bt.logging.info(f"Attempting to download {object_name} from {self.bucket_name} to {file_path}")
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(self.executor, self.client.download_file, self.bucket_name, object_name, file_path)
            bt.logging.success(f"Successfully downloaded!")
            return True
        except Exception as e:
            bt.logging.error(f"There was an issue with downloading: {e}")
            return False

    async def list_objects(self, prefix=None, recursive=True):
        """
        List objects in Cloudflare R2 storage.
        
        Args:
            prefix (str): Prefix to filter objects
            recursive (bool): Whether to list recursively
            
        Returns:
            list: List of objects
        """
        bt.logging.info(f"Listing objects in bucket: {self.bucket_name}")
        try:
            objects = await loop.run_in_executor(self.executor, self.client.list_objects_v2, self.bucket_name, prefix, recursive)
            bt.logging.success(f"Successfully listed objects!")
            return objects
        except Exception as e:
            bt.logging.error(f"There was an issue with listing objects: {e}")
            return []

    async def ensure_bucket_exists(self):
        """
        Ensure that the bucket exists in Cloudflare R2 storage.
        
        Returns:
            bool: True if the bucket exists, False otherwise
        """
        bt.logging.info(f"Ensuring that bucket {self.bucket_name} exists...")
        loop = asyncio.get_running_loop()
        try:
            exists = await loop.run_in_executor(self.executor, self.client.head_bucket, self.bucket_name)
            if not exists:
                await loop.run_in_executor(self.executor, self.client.create_bucket, self.bucket_name)
                bt.logging.success(f"Successfully created bucket {self.bucket_name}!")
            else:
                bt.logging.success(f"Bucket {self.bucket_name} already exists!")
            return True
        except ClientError as e:
            error_code = e.response['Error']['Code']
            if error_code == '404':
                bt.logging.error(f"Bucket {self.bucket_name} does not exist!")
                return False
            raise
            bt.logging.error(f"There was an issue with ensuring that the bucket exists: {e}")
            return False

            error_code = e.response['Error']['Code']
            if error_code == '404':
                bt.logging.error(f"Bucket {self.bucket_name} does not exist!")
                return False
            raise
        bt.logging.error(f"There was an issue with ensuring that the bucket exists: {e}")
        return False

    async def set_bucket_public_policy(self):
        """
        Set the bucket policy to allow public read access.
        
        Returns:
            bool: True if the public policy was set, False otherwise
        """
        bt.logging.info(f"Setting public policy for bucket {self.bucket_name}...")
        policy = {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Effect": "Allow",
                    "Principal": "*",
                    "Action": "s3:GetObject",
                    "Resource": f"arn:aws:s3:::{self.bucket_name}/*"
                }
            ]
        }
        
        try:
            loop = asyncio.get_running_loop()
            import json
            policy_str = json.dumps(policy)
            await loop.run_in_executor(
                self.executor, 
                lambda: self.client.put_bucket_policy(
                    Bucket=self.bucket_name,
                    Policy=policy_str
                )
            )
            bt.logging.success(f"Successfully set public policy!")
            return True
        except Exception as e:
            bt.logging.error(f"There was an issue with setting the public policy: {e}")
            return False

    async def delete_all_items(self):
        """
        Delete all items in the bucket.
        
        Returns:
            bool: True if the items were deleted, False otherwise
        """
        bt.logging.info(f"Deleting all items in bucket {self.bucket_name}...")
        try:
            objects = await self.list_objects()
            if not objects:
                bt.logging.info(f"No objects to delete in bucket {self.bucket_name}.")
                return True

            count = 0
            for obj in objects:
                bt.logging.info(f"Deleting object: {obj.object_name}")
                await self.delete_file(obj.object_name)
                count += 1
            bt.logging.success(f"Successfully deleted all {count} objects in bucket!")
            return True
        except Exception as e:
            bt.logging.error(f"There was an issue with deleting all items in bucket: {e}")
            return False

    async def get_presigned_url(self, object_name, expires=604800):
        """
        Get a presigned URL for an object.
        
        Args:
            object_name (str): Name of the object
            expires (int): Number of seconds until the URL expires
        
        Returns:
            str: The presigned URL
        """
        bt.logging.info(f"Getting presigned URL for object {object_name} in bucket {self.bucket_name}...")
        loop = asyncio.get_running_loop()
        
        def generate_url():
            return self.client.generate_presigned_url(
                'get_object',
                Params={
                    'Bucket': self.bucket_name,
                    'Key': object_name
                },
                ExpiresIn=expires
            )
            
        try:
            url = await loop.run_in_executor(self.executor, generate_url)
            bt.logging.success(f"Successfully got presigned URL!")
            return url
        except Exception as e:
            bt.logging.error(f"There was an issue with getting the presigned URL: {e}")
            return None

    def __del__(self):
        """
        Delete the client.
        """
        bt.logging.info(f"Deleting client...")
        try:
            if hasattr(self, 'executor') and self.executor:
                self.executor.shutdown(wait=False)
            bt.logging.success(f"Successfully deleted client!")
        except (TypeError, AttributeError, RuntimeError):
            bt.logging.error(f"There was an issue with deleting the client!")
            pass

def get_storage_client():
    """
    Get the storage client based on the bucket type.
    
    Returns:
        StorageClient: The storage client
    """
    bucket_type = SETTINGS.storage.bucket_type
    
    if bucket_type == "backblaze":
        return BackblazeClient(
            endpoint=SETTINGS.storage.endpoint,
            access_key=SETTINGS.storage.access_key,
            secret_key=SETTINGS.storage.secret_key,
            bucket_name=SETTINGS.storage.bucket_name,
        )
    elif bucket_type == "amazon_s3":
        return AmazonS3Client(
            endpoint=SETTINGS.storage.endpoint,
            access_key=SETTINGS.storage.access_key,
            secret_key=SETTINGS.storage.secret_key,
            bucket_name=SETTINGS.storage.bucket_name,
        )
    elif bucket_type == "cloudflare":
        return CloudflareR2Client(
            endpoint=SETTINGS.storage.endpoint,
            access_key=SETTINGS.storage.access_key,
            secret_key=SETTINGS.storage.secret_key,
            bucket_name=SETTINGS.storage.bucket_name,
        )
    else:
        raise ValueError(f"Unsupported bucket type: {bucket_type}")

storage_client = get_storage_client()