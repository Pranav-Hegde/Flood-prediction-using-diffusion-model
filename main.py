import torch
import argparse
import os
import sys

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.processors.data_loader import get_data_loaders
from models.condition_encoder import ConditionEncoder
from models.unet import UNet
from models.diffusion import DiffusionModel
from training.trainer import FloodDiffusionTrainer
from utils.helpers import setup_device, set_seed, count_parameters
from utils.config_loader import load_config, get_default_config

def get_config_with_defaults(config_path: str):
    """Load config with defaults"""
    try:
        config = load_config(config_path)
        print("Configuration loaded successfully")
    except FileNotFoundError:
        print(f"Config file not found: {config_path}, using defaults")
        config = get_default_config()
    
    # Ensure all sections are present
    default_config = get_default_config()
    for section, values in default_config.items():
        if section not in config:
            config[section] = values
            print(f"Added missing section: {section}")
        else:
            for key, value in values.items():
                if key not in config[section]:
                    config[section][key] = value
                    print(f"Using default value for {section}.{key}: {value}")
    
    return config

def main():
    parser = argparse.ArgumentParser(description='Train Flood Diffusion Model')
    parser.add_argument('--config', type=str, default='configs/optimized.yaml',
                       help='Path to configuration file')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume training')
    parser.add_argument('--eval', action='store_true',
                       help='Run evaluation only')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    args = parser.parse_args()

    # Set random seed
    set_seed(args.seed)

    # Load configuration
    config = get_config_with_defaults(args.config)

    # Setup device
    device = setup_device()

    # Create data loaders
    print("Loading data...")
    try:
        train_loader, val_loader = get_data_loaders(
            config['paths']['data_dir'],
            batch_size=config['training']['batch_size']
        )
        print(f"Training samples: {len(train_loader.dataset)}")
        print(f"Validation samples: {len(val_loader.dataset)}")
    except FileNotFoundError as e:
        print(f"Error loading data: {e}")
        print("Please generate synthetic data first by running:")
        print("python data/generators/synthetic_data.py")
        return

    # Initialize model components
    print("Initializing model...")
    condition_encoder = ConditionEncoder(
        hidden_dim=config['model']['condition_dim']
    )
    unet = UNet(
        in_channels=1,
        condition_dim=config['model']['condition_dim'],
        hidden_dims=config['model']['hidden_dims']
    )
    
    # Create a combined model
    class CombinedModel(torch.nn.Module):
        def __init__(self, encoder, unet):
            super().__init__()
            self.encoder = encoder
            self.unet = unet

        def forward(self, x, t, conditions):
            encoded_conditions = self.encoder(
                conditions['rainfall'],
                conditions['dem'],
                conditions['lulc']
            )
            return self.unet(x, t, encoded_conditions)

    combined_model = CombinedModel(condition_encoder, unet)
    
    # Initialize diffusion model
    diffusion_model = DiffusionModel(
        combined_model,
        timesteps=config['model']['diffusion_steps'],
        beta_schedule=config['model']['beta_schedule']
    )
    diffusion_model = diffusion_model.to(device)

    # Count parameters
    encoder_params = count_parameters(condition_encoder)
    unet_params = count_parameters(unet)
    total_params = encoder_params + unet_params
    print(f"Condition Encoder parameters: {encoder_params:,}")
    print(f"U-Net parameters: {unet_params:,}")
    print(f"Total trainable parameters: {total_params:,}")

    # Initialize optimizer
    optimizer = torch.optim.AdamW(
        diffusion_model.parameters(),
        lr=config['model']['learning_rate'],
        weight_decay=1e-6
    )

    # Resume training if checkpoint provided
    start_epoch = 0
    if args.resume:
        if os.path.exists(args.resume):
            print(f"Resuming from checkpoint: {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device)
            diffusion_model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            print(f"Resumed from epoch {start_epoch}")
        else:
            print(f"Checkpoint not found: {args.resume}")

    if args.eval:
        print("Evaluation mode not implemented in this version")
        return

    # Initialize trainer - FIXED: Using ImprovedFloodDiffusionTrainer instead of FloodDiffusionTrainer
    trainer = FloodDiffusionTrainer(
        model=diffusion_model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        config=config
    )

    # Start training
    print(f"Starting training for {config['training']['epochs']} epochs...")
    trainer.train(epochs=config['training']['epochs'])

    print("Training completed successfully!")

if __name__ == "__main__":
    main()