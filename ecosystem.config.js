/**
 * PM2 Ecosystem Configuration for EchoIC Subnet
 * 
 * This file configures PM2 to manage EchoIC miner and validator processes.
 * 
 * Before using:
 * 1. Update the arguments with your actual netuid, wallet name, and hotkey
 * 2. For miners: Adjust --voice_cloning.method if needed (xtts, bark, tortoise, rvc)
 * 3. For validators: Add wandb configuration arguments if needed
 * 
 * Usage:
 *   pm2 start ecosystem.config.js --only echoic-miner
 *   pm2 start ecosystem.config.js --only echoic-validator
 *   pm2 start ecosystem.config.js  # Start both
 */

module.exports = {
  apps: [
    {
      name: 'echoic-miner',
      script: 'python',
      args: 'neurons/miner.py --netuid <your_netuid> --wallet.name <wallet_name> --wallet.hotkey <hotkey_name> --voice_cloning.method xtts',
      interpreter: 'none',
      instances: 1,
      autorestart: true,
      watch: false,
      max_memory_restart: '8G',
      env: {
        NODE_ENV: 'production',
      },
      error_file: './logs/miner-error.log',
      out_file: './logs/miner-out.log',
      log_file: './logs/miner.log',
      time: true,
      merge_logs: true,
      kill_timeout: 10000,
      wait_ready: false,
    },
    {
      name: 'echoic-validator',
      script: 'python',
      args: 'neurons/validator.py --netuid <your_netuid> --wallet.name <wallet_name> --wallet.hotkey <hotkey_name>',
      interpreter: 'none',
      instances: 1,
      autorestart: true,
      watch: false,
      max_memory_restart: '8G',
      env: {
        NODE_ENV: 'production',
      },
      error_file: './logs/validator-error.log',
      out_file: './logs/validator-out.log',
      log_file: './logs/validator.log',
      time: true,
      merge_logs: true,
      kill_timeout: 10000,
      wait_ready: false,
    },
  ],
};

