# EchoIC — Decentralized Voice Cloning Network

> **Every voice tells a story. EchoIC preserves it.**

EchoIC is a Bittensor subnet that creates a decentralized marketplace for high-fidelity voice cloning technology. By combining distributed compute resources with sophisticated evaluation systems, EchoIC enables anyone to access professional-grade voice synthesis while ensuring quality through cryptographic verification.

---

## The Vision

Voice cloning technology has transformative potential—from personalized audiobooks and accessibility tools to content creation and multilingual communication. However, quality voice cloning requires significant computational resources and technical expertise.

EchoIC democratizes this capability by:

- **Distributing computation** across a global network of miners
- **Ensuring quality** through multi-dimensional evaluation metrics
- **Rewarding excellence** via token-based incentives aligned with performance
- **Maintaining transparency** through open-source validation protocols

The result is a self-improving network where the best voice cloning models rise to the top, and users benefit from continuously improving quality.

---

## How It Works

EchoIC operates as a three-party system:

### Miners
Provide voice cloning computation using state-of-the-art models (XTTS, Bark, Tortoise, RVC). Miners receive voice samples and transcripts, process them through their chosen voice cloning pipeline, and return synthesized audio results.

**What miners contribute:**
- GPU compute resources for model inference
- Voice cloning model implementations
- Reliable uptime and fast response times

### Validators
Orchestrate the network by distributing tasks, evaluating results, and maintaining quality standards. EchoIC validators use comprehensive metrics to assess each miner's output, ensuring only high-quality clones receive rewards.

**What validators evaluate:**
- **Text Accuracy**: Does the output match the intended transcript?
- **Voice Similarity**: How closely does the clone match the original voice?
- **Intonation**: Are natural speech patterns preserved?
- **Audio Quality**: Is the output free of artifacts and noise?

### The Network
Operates autonomously, matching voice cloning requests with available miners, verifying quality through consensus, and distributing rewards based on performance metrics.

---

## Getting Started

### Prerequisites

- **Python 3.8+** (Note: **Python <= 3.10 is mandatory for miners** due to TTS compatibility requirements)
- CUDA-capable GPU (recommended for miners)
- Bittensor wallet configured
- Registration on the EchoIC subnet (netuid)

### Installation

```bash
# Clone the repository
git clone https://github.com/echoic-labs/echo-bittensor-subnet.git
cd echo-bittensor-subnet

# Install Python dependencies
pip install -r requirements.txt

# Install additional requirements based on your role
# For miners:
pip install -r miner_additional_requirements.txt

# For validators:
pip install -r validator_additional_requirements.txt

# Install the package
pip install -e .

# (Optional) Install PM2 for process management (recommended for production)
npm install -g pm2

# Copy and configure .env file (see Configuration section below)
cp .env.example .env
# Miners: Update storage settings in .env
# Validators: Update API key in .env

# Create logs directory for PM2 (if using PM2)
mkdir -p logs
```

### Running as a Miner

**Important:** Miners **must** use Python <= 3.10 due to TTS library compatibility requirements. Python 3.11+ is not supported for miners.

Miner nodes process voice cloning requests using one of four supported methods:

1. **XTTS** (default) - Fast, high-quality synthesis
2. **Bark** - Expressive, multi-speaker support
3. **Tortoise** - High-fidelity, slower but precise
4. **RVC** - Real-time voice conversion

#### Storage Configuration

Miners **must** configure storage settings to upload generated audio results. Copy the example environment file and update it with your credentials:

```bash
# Copy the example file
cp .env.example .env

# Edit .env with your storage configuration
```

Update the following variables in your `.env` file:

```bash
# Storage provider type (backblaze, amazon_s3, or cloudflare)
BUCKET_TYPE=backblaze

# Storage endpoint URL
BUCKET_ENDPOINT=your-storage-endpoint.com

# Storage access credentials
BUCKET_ACCESS_KEY=your_access_key
BUCKET_SECRET_KEY=your_secret_key

# Storage bucket name
BUCKET_NAME=echo-bittensor-subnet
```

**Note:** The `.env` file will be automatically loaded when you run the miner. Keep your credentials secure and never commit the `.env` file to version control.

**Supported Storage Providers:**
- `backblaze` - Backblaze B2 Cloud Storage
- `amazon_s3` - Amazon S3
- `cloudflare` - Cloudflare R2

#### Running the Miner

**Option 1: Direct Execution**

```bash
# Start a miner node
python neurons/miner.py \
    --netuid <your_netuid> \
    --wallet.name <wallet_name> \
    --wallet.hotkey <hotkey_name> \
    --voice_cloning.method xtts
```

**Option 2: Using PM2 (Recommended for Production)**

PM2 is a process manager that keeps your miner running in the background, automatically restarts it on crashes, and manages logs.

```bash
# Install PM2 (if not already installed)
npm install -g pm2

# Edit ecosystem.config.js and update the miner arguments with your configuration
# Then start the miner with PM2
pm2 start ecosystem.config.js --only echoic-miner

# View logs
pm2 logs echoic-miner

# Check status
pm2 status

# Stop the miner
pm2 stop echoic-miner

# Restart the miner
pm2 restart echoic-miner

# Save PM2 configuration to start on system boot
pm2 save
pm2 startup
```

**Miner Requirements:**
- Stable internet connection
- Sufficient GPU memory (4GB+ recommended)
- Storage for model weights and temporary audio files
- Properly configured storage credentials for uploading results

### Running as a Validator

Validators coordinate the network, evaluate miner outputs, and set weights based on performance.

#### API Key Registration

**Validators are required to sign up on [echo-ic.com](https://echo-ic.com) to obtain an API key** for accessing the validator task server. After registration, copy the example environment file and update it with your API key:

```bash
# Copy the example file
cp .env.example .env

# Edit .env and set your API key
```

Update the `ECHO_API_KEY` variable in your `.env` file:

```bash
# API Key from echo-ic.com (REQUIRED)
ECHO_API_KEY=your_api_key_here
```

**Note:** The `.env` file will be automatically loaded when you run the validator. Keep your API key secure and never commit the `.env` file to version control.

The validator will use this API key to authenticate requests to the EchoIC task server.

#### Installing FFmpeg (Required for Validators)

Before running the validator neuron, validators must install FFmpeg:

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg
```

FFmpeg is required for audio processing and evaluation tasks.

#### Weights & Biases (wandb) Logging

EchoIC validators include built-in wandb logging to track performance metrics. Configure wandb options via command-line arguments:

```bash
# Enable wandb logging (enabled by default)
python neurons/validator.py \
    --netuid <your_netuid> \
    --wallet.name <wallet_name> \
    --wallet.hotkey <hotkey_name> \
    --wandb.project_name echo-validators \
    --wandb.entity opentensor-dev \
    --wandb.notes "My validator instance"

# Run wandb in offline mode
python neurons/validator.py \
    ... \
    --wandb.offline

# Disable wandb logging entirely
python neurons/validator.py \
    ... \
    --wandb.off
```

**Wandb Configuration Options:**
- `--wandb.project_name`: Project name for wandb runs (default: `echo-validators`)
- `--wandb.entity`: Wandb entity/username (default: `opentensor-dev`)
- `--wandb.notes`: Optional notes for the run
- `--wandb.offline`: Run wandb in offline mode (logs saved locally, sync later)
- `--wandb.off`: Disable wandb logging completely

#### Running the Validator

**Option 1: Direct Execution**

```bash
# Start a validator node
python neurons/validator.py \
    --netuid <your_netuid> \
    --wallet.name <wallet_name> \
    --wallet.hotkey <hotkey_name>
```

**Option 2: Using PM2 (Recommended for Production)**

PM2 is a process manager that keeps your validator running in the background, automatically restarts it on crashes, and manages logs.

```bash
# Install PM2 (if not already installed)
npm install -g pm2

# Edit ecosystem.config.js and update the validator arguments with your configuration
# Then start the validator with PM2
pm2 start ecosystem.config.js --only echoic-validator

# View logs
pm2 logs echoic-validator

# Check status
pm2 status

# Stop the validator
pm2 stop echoic-validator

# Restart the validator
pm2 restart echoic-validator

# Save PM2 configuration to start on system boot
pm2 save
pm2 startup
```

**Validator Configuration Options:**
- `--neuron.sample_size`: Number of miners to query per step (default: 50)
- `--neuron.epoch_length`: Blocks between weight updates (default: 100)
- `--neuron.moving_average_alpha`: Score smoothing factor (default: 0.1)
- `--neuron.timeout`: Timeout for forward calls in seconds (default: 10)
- `--neuron.num_concurrent_forwards`: Number of concurrent forwards (default: 1)

**What Validators Log to Wandb:**
- Step and block information
- Miner scores and rewards (mean, max, min, per-UID metrics)
- Evaluation metrics (text accuracy, voice similarity, intonation, audio quality)
- Weight setting statistics
- Metagraph sync events
- Network activity metrics

For detailed setup instructions, see our [Documentation](contrib/).

---

## Quality Metrics

EchoIC employs a rigorous evaluation framework to ensure voice cloning quality:

### Evaluation Dimensions

**Text Accuracy (0.0 - 1.0)**
Measures how accurately the generated audio matches the input transcript using automatic speech recognition and word-level comparison.

**Voice Similarity (0.0 - 1.0)**
Quantifies speaker identity preservation using speaker embeddings (ECAPA-VoxCeleb) and acoustic feature analysis (MFCC, pitch).

**Intonation Score (0.0 - 1.0)**
Evaluates prosodic similarity through pitch contour correlation and energy pattern matching.

**Audio Quality (0.0 - 1.0)**
Assesses technical audio characteristics including signal-to-noise ratio, clipping detection, and dynamic range.

**Overall Score**
Weighted combination of all metrics (30% text, 30% similarity, 30% intonation, 10% quality) providing a holistic quality measure.

### Minimum Thresholds

To receive rewards, miners must meet minimum thresholds:
- Overall Score: ≥ 0.8
- Text Accuracy: ≥ 0.8
- Voice Similarity: ≥ 0.8
- Intonation Score: ≥ 0.75
- Audio Quality: ≥ 0.85

These thresholds ensure only high-quality outputs are incentivized, maintaining network standards.

---

## Architecture

### Core Components

**Protocol Layer** (`echo/protocol.py`)
Defines the communication protocol between validators and miners, including the `CloneVoice` synapse for task distribution.

**Miner Pipeline** (`echo/miner/`)
Implements voice cloning pipelines using various models. Each pipeline handles:
- Audio preprocessing
- Model inference
- Post-processing and normalization
- Result storage and delivery

**Validator Evaluator** (`echo/validator/evaluator.py`)
Comprehensive evaluation system that assesses voice cloning quality across multiple dimensions using machine learning models and signal processing techniques.

**Reward System** (`echo/validator/reward.py`)
Implements reward calculation based on evaluation metrics and response time, favoring fast, high-quality outputs.

### Network Flow

1. Validator receives a voice cloning task (voice sample + transcript)
2. Validator selects miners based on current scores and availability
3. Miners process the request in parallel using their voice cloning models
4. Validator evaluates each response using the evaluation framework
5. Rewards are calculated based on quality metrics and response time
6. Scores are updated using exponential moving average
7. Weights are periodically set on-chain based on accumulated scores

---

## Development

### Project Structure

```
echo-bittensor-subnet/
├── echo/                  # Core package
│   ├── base/             # Base neuron classes
│   ├── miner/            # Voice cloning pipelines
│   ├── validator/        # Validation and evaluation
│   └── utils/            # Utilities and helpers
├── neurons/              # Entry points for miners/validators
├── tests/                # Test suite
└── contrib/              # Documentation and guides
```

### Code Style

We follow PEP 8 conventions and use type hints throughout. See `contrib/STYLE.md` for detailed guidelines.

### Contributing

Contributions are welcome! Please read `contrib/CONTRIBUTING.md` for guidelines on:
- Code review process
- Pull request workflow
- Testing requirements
- Documentation standards

---

## Configuration

### Environment Variables

Both miners and validators should store their configuration in a `.env` file located in the project root directory. This file is automatically loaded when you run the node.

**Quick Setup:**
```bash
# Copy the example file as a starting point
cp .env.example .env

# Edit .env with your actual credentials
```

#### For Miners

Update the `.env` file with your storage configuration (all storage fields are **REQUIRED**):

```bash
# Storage Configuration (REQUIRED for miners)
BUCKET_TYPE=backblaze                    # Storage provider: backblaze, amazon_s3, or cloudflare
BUCKET_ENDPOINT=your-storage-endpoint.com
BUCKET_ACCESS_KEY=your_access_key
BUCKET_SECRET_KEY=your_secret_key
BUCKET_NAME=echo-bittensor-subnet
```

#### For Validators

Update the `.env` file with your API key (obtained from [echo-ic.com](https://echo-ic.com)):

```bash
# API Key (REQUIRED for validators - obtain from https://echo-ic.com)
ECHO_API_KEY=your_api_key_here

# Optional: Custom server URL (defaults to https://echo-ic.com/api/v1/validator)
SERVER_URL=https://echo-ic.com/api/v1/validator
```

**Security Note:** 
- The `.env` file is automatically ignored by git (see `.gitignore`)
- Never commit your `.env` file or share it publicly
- Keep your API keys and storage credentials secure
- The `.env.example` file is safe to commit as it contains only placeholder values

### Command-Line Arguments

Both miners and validators support extensive configuration via command-line arguments. Use `--help` to see all options:

```bash
python neurons/miner.py --help
python neurons/validator.py --help
```

#### Common Arguments

**Wallet & Network:**
- `--wallet.name`: Wallet name
- `--wallet.hotkey`: Hotkey name
- `--netuid`: Subnet netuid
- `--subtensor.chain_endpoint`: Chain endpoint URL

**Miner-Specific:**
- `--voice_cloning.method`: Voice cloning method (xtts, bark, tortoise, rvc)
- `--neuron.device`: Device to run on (cuda/cpu)

**Validator-Specific:**
- `--wandb.project_name`: Wandb project name
- `--wandb.entity`: Wandb entity/username
- `--wandb.offline`: Enable offline mode
- `--wandb.off`: Disable wandb logging
- `--neuron.sample_size`: Miners to query per step
- `--neuron.epoch_length`: Blocks between weight updates

---

## Monitoring & Observability

The subnet includes built-in logging and monitoring capabilities:

- **Structured logging** via Bittensor's logging framework
- **State persistence** for validator scores and miner checkpoints
- **Event tracking** for debugging and analysis

---

## License

EchoIC is released under the MIT License. See `LICENSE` for details.

Copyright © 2025 EchoIC Labs

---

## Support & Community

**Documentation**: See `contrib/` for detailed guides and documentation

**Issues**: Report bugs or request features through GitHub Issues

**Discussions**: Join discussions about development, usage, and improvements

---

## Acknowledgments

Built on the [Bittensor](https://github.com/opentensor/bittensor) framework, enabling decentralized machine learning through cryptographic incentives.

Voice cloning models powered by:
- Coqui TTS (XTTS)
- Suno AI (Bark)
- James Betker (Tortoise)
- RVC Project

---

*EchoIC — Where every voice finds its place in the decentralized future.*
