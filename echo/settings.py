from pydantic_settings import BaseSettings
from .configs import (
    StorageConfig,
)
import bittensor as bt


class Settings(BaseSettings):
    storage: StorageConfig = StorageConfig()

    class Config:
        env_nested_delimiter = "__"


SETTINGS = Settings()
bt.logging.success(f"Configuration loaded correctly")