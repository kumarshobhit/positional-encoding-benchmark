import argparse
import yaml
import torch
import torch.nn as nn
import logging
import numpy as np
from pathlib import Path
import json
from datetime import datetime
import matplotlib.pyplot as plt
import math
from src.encodings.positional_encodings import SineSPE

from src.load_data import get_dataset
from src.models.TimeSeriesTransformer import TimeSeriesTransformer
from src.models.TSTransformerEncoder import TSTransformerEncoder
from src.utils import get_dataloaders

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def get_model(config, input_dim, num_classes, seq_len):
    """Initialize model based on config."""
    if config['model']['type'] == 'patch_embed':
        model = TimeSeriesTransformer(
            input_timesteps= seq_len,
            # config['model']['input_timesteps'],
            in_channels=input_dim,
            patch_size=config['model']['patch_size'],
            embedding_dim=config['model']['embedding_dim'],
            pos_encoding=config['model']['encoding'],
            num_transformer_layers=config['model']['num_layers'],
            num_heads=config['model']['num_heads'],
            dim_feedforward=config['model']['dim_feedforward'],
            dropout=config['model']['dropout'],
            num_classes=num_classes
        )
    else:  # batch_norm
        model = TSTransformerEncoder(
            feat_dim=input_dim,
            max_len=seq_len,
            # config['model']['input_timesteps'],
            d_model=config['model']['embedding_dim'],
            n_heads=config['model']['num_heads'],
            num_layers=config['model']['num_layers'],
            dim_feedforward=config['model']['dim_feedforward'],
            dropout=config['model']['dropout'],
            pos_encoding=config['model']['encoding'],
            num_classes=num_classes
        )
    return model

def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        # Create padding mask (assuming 0 is the padding value)
        padding_masks = (data != 0).all(dim=-1)
        output = model(data, padding_masks=padding_masks)

        # Handle one-hot vs integer labels
        if target.ndim > 1 and target.shape[1] > 1:
            target_indices = target.argmax(dim=1)
        else:
            target_indices = target

        loss = criterion(output, target_indices.long())
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target_indices).sum().item()
        
    accuracy = 100. * correct / total
    return total_loss / len(train_loader), accuracy

def validate(model, val_loader, criterion, device):

    """Validate the model."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            # Create padding mask (assuming 0 is the padding value)
            padding_masks = (data != 0).all(dim=-1)
            output = model(data, padding_masks=padding_masks)

            # Handle one-hot vs integer labels
            if target.ndim > 1 and target.shape[1] > 1:
                target_indices = target.argmax(dim=1)
            else:
                target_indices = target

            loss = criterion(output, target_indices.long())
            
            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target_indices).sum().item()
            
    accuracy = 100. * correct / total
    return total_loss / len(val_loader), accuracy

def plot_input_and_encoding(model, data_loader, device, config):
    """
    Plots the projected input, the positional encoding, and their sum for a single sample.
    Saves the plot to the 'plots' directory.
    """
    if not isinstance(model, TSTransformerEncoder):
        logger.info(f"Plotting is only implemented for TSTransformerEncoder, but model is {type(model).__name__}. Skipping plot.")
        return
    
    pos_encoding_layer = model.pos_enc
    if not isinstance(pos_encoding_layer, SineSPE):
         logger.info(f"Plotting is only implemented for SineSPE, but model uses {type(pos_encoding_layer).__name__}. Skipping plot.")
         return

    logger.info("Generating input and positional encoding plot...")
    model.eval()
    data, target = next(iter(data_loader))
    data = data.to(device)

    sample_data = data[0:1]

    inp = sample_data.permute(1, 0, 2)
    projected_input = model.project_inp(inp) * math.sqrt(model.d_model)

    pe_tensor = pos_encoding_layer.sine[:projected_input.size(0), :]

    output_with_pe = projected_input + pe_tensor

    projected_input_np = projected_input.squeeze(1).detach().cpu().numpy()
    pe_tensor_np = pe_tensor.squeeze(1).detach().cpu().numpy()
    output_with_pe_np = output_with_pe.squeeze(1).detach().cpu().numpy()

    feature_to_plot = 0
    seq_len = projected_input_np.shape[0]

    fig, axs = plt.subplots(3, 1, figsize=(15, 10), sharex=True)
    fig.suptitle(f"Input vs. Positional Encoding ({config['model']['encoding']}) for Dataset: {config['dataset']['name']}", fontsize=16)

    axs[0].plot(range(seq_len), projected_input_np[:, feature_to_plot], label=f'Dimension {feature_to_plot}')
    axs[0].set_title('Projected Input (before Positional Encoding)')
    axs[0].set_ylabel('Value')
    axs[0].legend()
    axs[0].grid(True, linestyle='--')

    axs[1].plot(range(seq_len), pe_tensor_np[:, feature_to_plot], label=f'Dimension {feature_to_plot}', color='orange')
    axs[1].set_title(f'Positional Encoding ({type(pos_encoding_layer).__name__})')
    axs[1].set_ylabel('Value')
    axs[1].legend()
    axs[1].grid(True, linestyle='--')

    axs[2].plot(range(seq_len), output_with_pe_np[:, feature_to_plot], label=f'Dimension {feature_to_plot}', color='green')
    axs[2].set_title('Projected Input + Positional Encoding')
    axs[2].set_xlabel('Time Step')
    axs[2].set_ylabel('Value')
    axs[2].legend()
    axs[2].grid(True, linestyle='--')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    plots_dir = Path('plots')
    plots_dir.mkdir(exist_ok=True)
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"plot_{config['dataset']['name'].replace(' ', '_')}_{config['model']['type']}_{config['model']['encoding']}_{timestamp_str}.png"
    filepath = plots_dir / filename
    plt.savefig(filepath)
    logger.info(f"Input and encoding plot saved to {filepath}")
    plt.close(fig)

def run_experiment(model, data, config):
    """Run training and evaluation."""
    device = torch.device(config['training']['device'])
    model = model.to(device)
    
    X_train, y_train, X_valid, y_valid, X_test, y_test, k_size, EPOCHS, t_names = data
    
    # Create dataloaders
    train_loader, valid_loader, test_loader = get_dataloaders(
        X_train, y_train, X_valid, y_valid, X_test, y_test,
        batch_size=config['training']['batch_size']
    )
    
    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=config['training']['learning_rate']
    )
    
    # Training loop
    best_val_acc = 0
    for epoch in range(config['training']['epochs']):
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = validate(model, valid_loader, criterion, device)
        
        logger.info(f'Epoch: {epoch}')
        logger.info(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        logger.info(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model, epoch, val_acc, config)
    
    # Test best model
    model = load_best_checkpoint(model, config)
    test_loss, test_acc = validate(model, test_loader, criterion, device)
    logger.info(f'Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%')
    
    return {
        'test_accuracy': test_acc,
        'best_val_accuracy': best_val_acc
    }

def save_checkpoint(model, epoch, val_acc, config):
    """Save model checkpoint."""
    checkpoint_dir = Path('checkpoints')
    checkpoint_dir.mkdir(exist_ok=True)
    
    checkpoint_path = checkpoint_dir / f"model_{config['model']['type']}_{config['model']['encoding']}_epoch{epoch}.pt"
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'val_acc': val_acc,
        'config': config
    }, checkpoint_path)

def load_best_checkpoint(model, config):
    """Load the best checkpoint for testing."""
    checkpoint_dir = Path('checkpoints')
    checkpoints = list(checkpoint_dir.glob(f"model_{config['model']['type']}_{config['model']['encoding']}*.pt"))
    best_checkpoint = max(checkpoints, key=lambda x: torch.load(x)['val_acc'])
    
    checkpoint = torch.load(best_checkpoint)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='src/config/config.yaml')
    args = parser.parse_args()

    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Load dataset
    data = get_dataset(config['dataset']['name'])
    
    # Create model
    input_dim = data[0].shape[2]  # X_train.shape[2]
    seq_len = data[0].shape[1]

    # Create a temporary dataloader for plotting
    temp_plot_loader = get_dataloaders(
        data[0], data[1], data[2], data[3], data[4], data[5],
        batch_size=config['training']['batch_size']
    )[0]

    y_train_tensor = data[1]
    if isinstance(y_train_tensor, np.ndarray):
        y_train_tensor = torch.from_numpy(y_train_tensor)
        # This line was modifying the tuple `data` which is not ideal.
        # The y_train tensor is passed to get_dataloaders later anyway.
        # Let's create a new data tuple to be safe.
        data = (data[0], y_train_tensor, *data[2:])

    # Correctly determine num_classes for one-hot or integer labels
    if y_train_tensor.ndim > 1 and y_train_tensor.shape[1] > 1:
        num_classes = y_train_tensor.shape[1]
    else:
        num_classes = len(torch.unique(y_train_tensor))
        
    model = get_model(config, input_dim, num_classes, seq_len)

    # Run experiment
    results = run_experiment(model, data, config)
    logger.info(f"Final Results: {results}")

    # Generate plot for visualization
    plot_input_and_encoding(model, temp_plot_loader, torch.device(config['training']['device']), config)

    # Run experiment
    results = run_experiment(model, data, config)
    logger.info(f"Final Results: {results}")


    # --- Save results to JSON file ---
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)

    # Combine config and results
    experiment_data = {
        'timestamp': datetime.now().isoformat(),
        'config': config,
        'results': results,
        'model_details': {
            'name': model.__class__.__name__,
            'total_parameters': sum(p.numel() for p in model.parameters()),
            'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
            'input_dim': input_dim,
            'num_classes': num_classes,
            'sequence_len': seq_len
        }
    }

    # Generate a unique filename
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"results_{config['dataset']['name'].replace(' ', '_')}_{config['model']['type']}_{config['model']['encoding']}_{timestamp_str}.json"
    with open(results_dir / filename, 'w') as f:
        json.dump(experiment_data, f, indent=4)
    logger.info(f"Experiment results saved to {results_dir / filename}")


if __name__ == '__main__':
    main()
