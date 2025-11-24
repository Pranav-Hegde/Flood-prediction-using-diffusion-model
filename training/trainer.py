import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import os
import yaml
import time

class BalancedFloodLoss(nn.Module):
    """Balanced loss function to handle both over and under prediction"""
    def __init__(self, flood_weight=2.0, background_weight=1.0, focus_threshold=0.3):
        super().__init__()
        self.flood_weight = flood_weight
        self.background_weight = background_weight
        self.focus_threshold = focus_threshold
        self.mse_loss = nn.MSELoss(reduction='none')
        
    def forward(self, pred_noise, true_noise, flood_mask=None):
        # Calculate per-pixel MSE
        loss = self.mse_loss(pred_noise, true_noise)
        
        if flood_mask is not None:
            # Create balanced weight map
            weight_map = torch.ones_like(flood_mask) * self.background_weight
            
            # Flood areas get higher weight
            flood_areas = flood_mask > self.focus_threshold
            weight_map[flood_areas] = self.flood_weight
            
            # Apply weights
            weighted_loss = loss * weight_map
            return weighted_loss.mean()
        
        return loss.mean()

class TrainingMonitor:
    """Simplified training monitor"""
    def __init__(self, log_dir):
        os.makedirs(log_dir, exist_ok=True)
        self.log_dir = log_dir
        
    def log_samples(self, epoch, conditions, real_mask, generated_mask):
        """Log sample predictions"""
        try:
            # Convert to numpy for analysis
            real_np = real_mask.cpu().numpy()
            pred_np = generated_mask.cpu().numpy()
            
            # Calculate metrics
            mse = np.mean((real_np - pred_np) ** 2)
            real_area = np.mean(real_np > 0.5)
            pred_area = np.mean(pred_np > 0.5)
            
            print(f"📊 Sample Analysis - MSE: {mse:.4f}, Real: {real_area:.3f}, Pred: {pred_area:.3f}")
            
        except Exception as e:
            print(f"⚠️  Sample logging error: {e}")
    
    def close(self):
        pass

class FloodDiffusionTrainer:
    def __init__(self, model, train_loader, val_loader, optimizer, device, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.device = device
        self.config = config
        
        # Initialize with more balanced loss
        self.loss_fn = BalancedFloodLoss(flood_weight=2.0, background_weight=1.0, focus_threshold=0.3)
        self.current_epoch = 0
        
        self.monitor = TrainingMonitor(config['paths']['log_dir'])
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        
        os.makedirs(config['paths']['checkpoint_dir'], exist_ok=True)
        
        # Performance optimizations
        torch.set_float32_matmul_precision('medium')
        if device.type == 'cpu':
            max_threads = min(4, os.cpu_count())
            torch.set_num_threads(max_threads)
            os.environ['OMP_NUM_THREADS'] = str(max_threads)
            os.environ['MKL_NUM_THREADS'] = str(max_threads)
            print(f"CPU optimization: Using {max_threads} threads")
        
        # Gradient accumulation
        self.gradient_accumulation_steps = max(1, 16 // config['training']['batch_size'])
        print(f"Gradient accumulation: {self.gradient_accumulation_steps} steps")
        
        # Training statistics
        self.epoch_times = []
        self.best_epoch = 0
        self.train_losses = []
        self.val_losses = []
        
        # Flood prediction monitoring
        self.flood_area_real_history = []
        self.flood_area_pred_history = []
        self.over_prediction_count = 0

    def _analyze_flood_distribution(self):
        """Enhanced flood distribution analysis"""
        print("🔍 Analyzing flood distribution in training data...")
        
        flood_areas = []
        for batch in self.train_loader:
            flood_masks = batch['flood_mask'].numpy()
            areas = np.mean(flood_masks > 0.5, axis=(1,2,3))
            flood_areas.extend(areas)
        
        mean_flood = np.mean(flood_areas)
        std_flood = np.std(flood_areas)
        
        print(f"📊 Training data flood statistics:")
        print(f"   Mean flood area: {mean_flood:.4f}")
        print(f"   Std flood area: {std_flood:.4f}")
        print(f"   Samples with >10% flood: {np.mean(np.array(flood_areas) > 0.1):.1%}")
        print(f"   Samples with >20% flood: {np.mean(np.array(flood_areas) > 0.2):.1%}")
        
        # Dynamic loss adjustment based on data analysis
        if mean_flood < 0.05:
            print("⚠️  LOW flood area - using balanced weights")
            self.loss_fn = BalancedFloodLoss(flood_weight=3.0, background_weight=1.0)
        elif mean_flood > 0.3:
            print("⚠️  HIGH flood area - reducing flood weight")
            self.loss_fn = BalancedFloodLoss(flood_weight=1.5, background_weight=1.0)
        else:
            print("✅ Good flood coverage - using standard weights")
        
        return mean_flood

    def _adjust_loss_weights(self, epoch, real_area, pred_area):
        """Dynamically adjust loss weights based on prediction behavior"""
        if real_area > 0.01:  # Only adjust if there's significant flood area
            pred_ratio = pred_area / real_area
            
            # If severe over-prediction
            if pred_ratio > 2.0 and epoch > 5:
                self.over_prediction_count += 1
                # Reduce flood weight and increase background weight
                new_flood_weight = max(1.0, self.loss_fn.flood_weight - 0.1)
                new_bg_weight = min(2.0, self.loss_fn.background_weight + 0.05)
                
                self.loss_fn.flood_weight = new_flood_weight
                self.loss_fn.background_weight = new_bg_weight
                
                print(f"🔄 Adjusting weights - Over-prediction detected")
                print(f"   Flood weight: {new_flood_weight:.2f}, Background weight: {new_bg_weight:.2f}")
            
            # If under-prediction
            elif pred_ratio < 0.7 and epoch > 10:
                new_flood_weight = min(4.0, self.loss_fn.flood_weight + 0.1)
                self.loss_fn.flood_weight = new_flood_weight
                print(f"🔄 Increasing flood weight to: {new_flood_weight:.2f}")

    def train_epoch(self, epoch):
        self.current_epoch = epoch
        self.model.train()
        total_loss = 0
        steps = 0
        
        start_time = time.time()
        
        # Analyze data on first epoch
        if epoch == 0:
            self.avg_flood_area = self._analyze_flood_distribution()
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}', leave=False, mininterval=1.0)
        
        self.optimizer.zero_grad()
        
        for i, batch in enumerate(pbar):
            # Move data to device
            rainfall = batch['rainfall'].to(self.device, non_blocking=True)
            dem = batch['dem'].to(self.device, non_blocking=True)
            lulc = batch['lulc'].to(self.device, non_blocking=True)
            flood_mask = batch['flood_mask'].to(self.device, non_blocking=True)
            
            conditions = {
                'rainfall': rainfall,
                'dem': dem,
                'lulc': lulc
            }
            
            # Sample timesteps
            t = torch.randint(0, self.model.timesteps, (flood_mask.size(0),), device=self.device)
            
            # Forward pass
            noisy_maps, noise = self.model.forward_diffusion(flood_mask, t)
            pred_noise = self.model.model(noisy_maps, t, conditions)
            
            # Calculate loss
            loss = self.loss_fn(pred_noise, noise, flood_mask)
            loss = loss / self.gradient_accumulation_steps
            
            loss.backward()
            
            if (i + 1) % self.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                self.optimizer.zero_grad()
            
            total_loss += loss.item() * self.gradient_accumulation_steps
            steps += 1
            
            # Update progress bar
            if i % 10 == 0:
                pbar.set_postfix({'loss': f'{loss.item() * self.gradient_accumulation_steps:.4f}'})
        
        # Handle remaining gradients
        if len(self.train_loader) % self.gradient_accumulation_steps != 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.optimizer.zero_grad()
        
        epoch_time = time.time() - start_time
        self.epoch_times.append(epoch_time)
        
        avg_epoch_time = np.mean(self.epoch_times[-5:]) if len(self.epoch_times) >= 5 else epoch_time
        remaining_epochs = self.config['training']['epochs'] - epoch - 1
        remaining_time = avg_epoch_time * remaining_epochs / 3600
        
        print(f"Epoch {epoch} completed in {epoch_time:.1f}s - Avg: {avg_epoch_time:.1f}s - Est. remaining: {remaining_time:.1f}h")
        
        avg_loss = total_loss / max(steps, 1)
        self.train_losses.append(avg_loss)
        return avg_loss
    
    def _check_flood_prediction_quality(self, real_mask, pred_mask, epoch):
        """Check prediction quality and trigger weight adjustment"""
        with torch.no_grad():
            real_binary = (real_mask > 0.5).float()
            pred_binary = (pred_mask > 0.5).float()
            
            real_flood_area = torch.mean(real_binary).item()
            pred_flood_area = torch.mean(pred_binary).item()
            
            self.flood_area_real_history.append(real_flood_area)
            self.flood_area_pred_history.append(pred_flood_area)
            
            print(f"🌊 Flood Areas - Real: {real_flood_area:.3f}, Pred: {pred_flood_area:.3f}")
            
            # Trigger weight adjustment
            self._adjust_loss_weights(epoch, real_flood_area, pred_flood_area)

    def validate(self, epoch):
        self.model.eval()
        total_val_loss = 0
        
        with torch.no_grad():
            for i, batch in enumerate(self.val_loader):
                rainfall = batch['rainfall'].to(self.device, non_blocking=True)
                dem = batch['dem'].to(self.device, non_blocking=True)
                lulc = batch['lulc'].to(self.device, non_blocking=True)
                flood_mask = batch['flood_mask'].to(self.device, non_blocking=True)
                
                conditions = {
                    'rainfall': rainfall,
                    'dem': dem,
                    'lulc': lulc
                }
                
                # Sample timesteps for validation
                t = torch.randint(0, min(200, self.model.timesteps), (flood_mask.size(0),), device=self.device)
                
                noisy_maps, noise = self.model.forward_diffusion(flood_mask, t)
                pred_noise = self.model.model(noisy_maps, t, conditions)
                
                loss = self.loss_fn(pred_noise, noise, flood_mask)
                total_val_loss += loss.item()
        
        avg_val_loss = total_val_loss / len(self.val_loader)
        print(f"Validation completed - Loss: {avg_val_loss:.4f}")
        
        # Log sample predictions
        if epoch % 5 == 0 or epoch < 5:
            self._log_sample_predictions(epoch)
            
        return avg_val_loss
    
    def _log_sample_predictions(self, epoch):
        """Log sample predictions for visualization"""
        self.model.eval()
        with torch.no_grad():
            try:
                sample_batch = next(iter(self.val_loader))
                rainfall = sample_batch['rainfall'][:1].to(self.device, non_blocking=True)
                dem = sample_batch['dem'][:1].to(self.device, non_blocking=True)
                lulc = sample_batch['lulc'][:1].to(self.device, non_blocking=True)
                real_mask = sample_batch['flood_mask'][:1].to(self.device, non_blocking=True)
                
                conditions = {
                    'rainfall': rainfall,
                    'dem': dem,
                    'lulc': lulc
                }
                
                generated_mask = self.model.sample(conditions, num_samples=1)
                
                self._check_flood_prediction_quality(real_mask, generated_mask, epoch)
                
                self.monitor.log_samples(
                    epoch,
                    conditions,
                    real_mask,
                    generated_mask
                )
            except Exception as e:
                print(f"⚠️  Error in sample logging: {e}")
    
    def save_checkpoint(self, epoch, val_loss, is_best=False):
        """Save checkpoint with optimization state"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'config': self.config,
            'loss_fn_state': {
                'flood_weight': self.loss_fn.flood_weight,
                'background_weight': self.loss_fn.background_weight
            }
        }
        
        if is_best:
            best_path = f"{self.config['paths']['checkpoint_dir']}/best_model.pth"
            torch.save(checkpoint, best_path)
            self.best_epoch = epoch
            print(f"🏆 New best model saved: {best_path} (val_loss: {val_loss:.4f})")
        
        if epoch % self.config['training']['save_interval'] == 0:
            checkpoint_path = f"{self.config['paths']['checkpoint_dir']}/checkpoint_epoch_{epoch}.pth"
            torch.save(checkpoint, checkpoint_path)
            print(f"💾 Checkpoint saved: {checkpoint_path}")
    
    def train(self, epochs):
        """Main training loop"""
        print("🚀 Starting FLOOD-OPTIMIZED training...")
        print(f"📊 Training on: {self.device}")
        print(f"� Training samples: {len(self.train_loader.dataset)}")
        print(f"🎯 Validation samples: {len(self.val_loader.dataset)}")
        print(f"🎯 Using BALANCED FLOOD loss")
        print(f"🎯 Initial flood weight: {self.loss_fn.flood_weight}")
        
        total_start_time = time.time()
        
        for epoch in range(epochs):
            epoch_start_time = time.time()
            
            # Training phase
            train_loss = self.train_epoch(epoch)
            
            # Validation phase
            if epoch % 2 == 0 or epoch < 10:
                val_loss = self.validate(epoch)
            else:
                val_loss = self.best_val_loss
            
            epoch_time = time.time() - epoch_start_time
            
            print(f"📋 Epoch {epoch:3d} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | Time: {epoch_time:.1f}s")
            
            # Check for improvement
            if val_loss < self.best_val_loss:
                improvement = self.best_val_loss - val_loss
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self.save_checkpoint(epoch, val_loss, is_best=True)
                print(f"🎯 Improvement: {improvement:.4f}")
            else:
                self.patience_counter += 1
                print(f"⏳ No improvement for {self.patience_counter} epochs")
            
            # Save regular checkpoint
            if epoch % self.config['training']['save_interval'] == 0:   
                self.save_checkpoint(epoch, val_loss)
            
            # Early stopping
            if self.patience_counter >= self.config['training']['early_stopping_patience']:
                print(f"🛑 Early stopping triggered at epoch {epoch}")
                break
        
        total_time = time.time() - total_start_time
        hours = int(total_time // 3600)
        minutes = int((total_time % 3600) // 60)
        
        print(f"✅ Training completed in {hours}h {minutes}m!")
        self.monitor.close()
        return self.best_val_loss