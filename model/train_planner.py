"""
Usage:
    python3 -m model.train_planner --model transformer_planner --epochs 50 --batch_size 64
    python3 -m model.train_planner --model cnn_planner --epochs 100 --batch_size 32
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from pathlib import Path

from .models import MODEL_FACTORY, save_model
from .metrics import PlannerMetric
from .datasets.road_dataset import load_data


def train_epoch(model, dataloader, optimizer, criterion, device, epoch, total_epochs, model_name=''):
    model.train()
    total_loss = 0.0
    metric = PlannerMetric()
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{total_epochs}')
    for batch in pbar:
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        
        optimizer.zero_grad()
        
        if 'image' in batch:
            pred_waypoints = model(image=batch['image'])
        else:
            pred_waypoints = model(
                track_left=batch['track_left'],
                track_right=batch['track_right']
            )
        
        if model_name == 'transformer_planner':
            mse_loss = criterion(pred_waypoints, batch['waypoints'])
            
            longitudinal_error = torch.abs(pred_waypoints[:, :, 1] - batch['waypoints'][:, :, 1])  
            lateral_error = torch.abs(pred_waypoints[:, :, 0] - batch['waypoints'][:, :, 0])  
            
            mask = batch['waypoints_mask']
            longitudinal_loss = torch.sum(longitudinal_error * mask) / torch.sum(mask)
            lateral_loss = torch.sum(lateral_error * mask) / torch.sum(mask)
            
            loss = 0.3 * longitudinal_loss + 1.5 * lateral_loss + 0.2 * mse_loss
        else:
            loss = criterion(pred_waypoints, batch['waypoints'])
        
        loss.backward()
        
        if model_name == 'transformer_planner':
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        metric.add(pred_waypoints, batch['waypoints'], batch['waypoints_mask'])
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'avg_loss': f'{total_loss / (pbar.n + 1):.4f}'
        })
    
    metrics = metric.compute()
    avg_loss = total_loss / len(dataloader)
    
    return avg_loss, metrics


def validate_epoch(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    metric = PlannerMetric()
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Validating'):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            
            if 'image' in batch:
                pred_waypoints = model(image=batch['image'])
            else:
                pred_waypoints = model(
                    track_left=batch['track_left'],
                    track_right=batch['track_right']
                )
            
            loss = criterion(pred_waypoints, batch['waypoints'])
            
            total_loss += loss.item()
            metric.add(pred_waypoints, batch['waypoints'], batch['waypoints_mask'])
    
    metrics = metric.compute()
    avg_loss = total_loss / len(dataloader)
    
    return avg_loss, metrics


def train_model(model_name, train_path, val_path, args):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = MODEL_FACTORY[model_name]()
    model = model.to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    if model_name == 'cnn_planner':
        transform_pipeline = 'default' 
    else:
        transform_pipeline = 'state_only' 
    
    train_loader = load_data(
        train_path,
        transform_pipeline=transform_pipeline,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers
    )
    
    val_loader = load_data(
        val_path,
        transform_pipeline=transform_pipeline,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )
    
    criterion = nn.MSELoss()
    
    if model_name == 'transformer_planner':
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-6, betas=(0.9, 0.98))
        warmup_epochs = 20
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / warmup_epochs
            else:
                return 0.7 * (1 + np.cos(np.pi * (epoch - warmup_epochs) / (args.epochs - warmup_epochs)))
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)
    
    best_val_loss = float('inf')
    best_metrics = None
    
    print(f"\nStarting training for {args.epochs} epochs...")
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    
    for epoch in range(args.epochs):
        train_loss, train_metrics = train_epoch(
            model, train_loader, optimizer, criterion, device, epoch, args.epochs, args.model
        )
        
        val_loss, val_metrics = validate_epoch(model, val_loader, criterion, device)
        
        scheduler.step()
        
        print(f"\nEpoch {epoch+1}/{args.epochs}:")
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"Train L1: {train_metrics['l1_error']:.4f} | Val L1: {val_metrics['l1_error']:.4f}")
        print(f"Train Long: {train_metrics['longitudinal_error']:.4f} | Val Long: {val_metrics['longitudinal_error']:.4f}")
        print(f"Train Lat: {train_metrics['lateral_error']:.4f} | Val Lat: {val_metrics['lateral_error']:.4f}")
        print(f"LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_metrics = val_metrics
            model_path = save_model(model)
            print(f"New best model saved to {model_path}")
        
        print("-" * 50)
    
    print(f"\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best metrics:")
    print(f"  L1 Error: {best_metrics['l1_error']:.4f}")
    print(f"  Longitudinal Error: {best_metrics['longitudinal_error']:.4f}")
    print(f"  Lateral Error: {best_metrics['lateral_error']:.4f}")
    
    if model_name == 'transformer_planner':
        long_req, lat_req = 0.2, 0.6
    elif model_name == 'cnn_planner':
        long_req, lat_req = 0.30, 0.45
    else:
        long_req, lat_req = float('inf'), float('inf')
    
    if (best_metrics['longitudinal_error'] < long_req and 
        best_metrics['lateral_error'] < lat_req):
        print(f"✅ Model meets requirements!")
    else:
        print(f"❌ Model does not meet requirements:")
        print(f"   Longitudinal: {best_metrics['longitudinal_error']:.4f} (req: < {long_req})")
        print(f"   Lateral: {best_metrics['lateral_error']:.4f} (req: < {lat_req})")


def main():
    parser = argparse.ArgumentParser(description='Train planner models')
    parser.add_argument('--model', type=str, required=True, 
                       choices=['mlp_planner', 'transformer_planner', 'cnn_planner'],
                       help='Model to train')
    parser.add_argument('--train_path', type=str, default='drive_data/train',
                       help='Path to training data')
    parser.add_argument('--val_path', type=str, default='drive_data/val',
                       help='Path to validation data')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=2,
                       help='Number of data loader workers')
    
    args = parser.parse_args()
    
    if args.model == 'transformer_planner':
        if args.lr == 1e-3:  
            args.lr = 8e-5  
        if args.epochs == 50:  
            args.epochs = 300  
        if args.batch_size == 64:  
            args.batch_size = 16  
    elif args.model == 'cnn_planner':
        if args.batch_size == 64:  
            args.batch_size = 32  
        if args.epochs == 50:  
            args.epochs = 80  
    
    print(f"Training {args.model} with the following parameters:")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Train path: {args.train_path}")
    print(f"  Val path: {args.val_path}")
    
    train_model(args.model, args.train_path, args.val_path, args)


if __name__ == "__main__":
    main()
