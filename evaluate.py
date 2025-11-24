import argparse
import os
import sys
import torch

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.processors.data_loader import get_data_loaders
from models.condition_encoder import ConditionEncoder
from models.unet import UNet
from models.diffusion import DiffusionModel
from training.trainer import FloodDiffusionTrainer
from utils.helpers import setup_device, set_seed, count_parameters
from utils.config_loader import load_config, get_default_config


def get_config_with_defaults(config_path: str):
    """Load config and fill missing defaults."""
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
        else:
            for key, value in values.items():
                if key not in config[section]:
                    config[section][key] = value
    return config


def main():
    parser = argparse.ArgumentParser(description='Evaluate Flood Diffusion Model')
    parser.add_argument('--config', type=str, default='configs/config.yaml', help='Path to configuration file')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth', help='Path to model checkpoint')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()

    set_seed(args.seed)
    config = get_config_with_defaults(args.config)
    device = setup_device()

    # Data loaders (use same batch size as training for consistency)
    train_loader, val_loader = get_data_loaders(
        config['paths']['data_dir'],
        batch_size=config['training']['batch_size']
    )

    # Build model components
    condition_encoder = ConditionEncoder(hidden_dim=config['model']['condition_dim'])
    unet = UNet(
        in_channels=1,
        condition_dim=config['model']['condition_dim'],
        hidden_dims=config['model']['hidden_dims']
    )

    class CombinedModel(torch.nn.Module):
        def __init__(self, encoder, unet):
            super().__init__()
            self.encoder = encoder
            self.unet = unet
        def forward(self, x, t, conditions):
            encoded_conditions = self.encoder(
                conditions['rainfall'], conditions['dem'], conditions['lulc']
            )
            return self.unet(x, t, encoded_conditions)

    combined_model = CombinedModel(condition_encoder, unet)
    diffusion_model = DiffusionModel(
        combined_model,
        timesteps=config['model']['diffusion_steps'],
        beta_schedule=config['model']['beta_schedule']
    )
    diffusion_model = diffusion_model.to(device)

    # Load checkpoint
    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device)
        diffusion_model.load_state_dict(ckpt['model_state_dict'])
        print(f"Loaded checkpoint from epoch {ckpt.get('epoch', 'N/A')}, val_loss {ckpt.get('val_loss', 'N/A')}")
    else:
        print(f"Checkpoint not found: {args.checkpoint}")
        return

    # Dummy optimizer (required by trainer but not used for evaluation)
    optimizer = torch.optim.AdamW(diffusion_model.parameters(), lr=config['model']['learning_rate'])

    trainer = FloodDiffusionTrainer(
        model=diffusion_model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        config=config
    )

    # Run validation on the loaded checkpoint
    print("🔎 Running validation on the checkpoint...")
    val_loss = trainer.validate(0)  # epoch index placeholder
    print(f"✅ Validation loss: {val_loss:.4f}")

    # Generate sample predictions for visual inspection
    print("🖼 Generating sample predictions for visual inspection...")
    trainer._log_sample_predictions(epoch=0)
if __name__ == '__main__':
    main()
