from pydantic import BaseModel, Field
from dotenv import load_dotenv
import os

load_dotenv()

class ServerConfig(BaseModel):
    url: str = Field(default=os.getenv("SERVER_URL", "https://echo-ic.com/api/trpc/syntheticDataValidation"))
    api_key: str = Field(default=os.getenv("ECHO_API_KEY", "YOUR_API_KEY"))