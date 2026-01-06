from pydantic import BaseModel, Field
from enum import Enum
from dotenv import load_dotenv
import os

load_dotenv()

class BucketType(str, Enum):
    BACKBLAZE = "backblaze"
    AMAZON_S3 = "amazon_s3"
    CLOUDFLARE = "cloudflare"

class StorageConfig(BaseModel):
    bucket_type: BucketType = Field(
        default=os.getenv("BUCKET_TYPE", "backblaze"),
        description="Type of bucket service"
    )
    endpoint: str = Field(default=os.getenv("BUCKET_ENDPOINT", "localhost:9000"))
    access_key: str = Field(default=os.getenv("BUCKET_ACCESS_KEY", "YOUR_ACCESS_KEY"))
    secret_key: str = Field(default=os.getenv("BUCKET_SECRET_KEY", "YOUR_SECRET_KEY"))
    bucket_name: str = Field(default=os.getenv("BUCKET_NAME", "echo-bittensor-subnet"))
    secure: bool = Field(default=True)