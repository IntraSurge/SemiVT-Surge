import sys
sys.path.append('/projects/0/prjs0797/Yiping/SVFormer/TemporalModel')
import os
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from mstcn import MSTCN
from feature_dataset_Cholec80 import VideoFeatureDataset_Cholec80
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, jaccard_score, f1_score
from itertools import groupby
import datetime
import yaml
import random


# Create a DataLoader for different dataset modes
def get_dataloaders(feature_dir, annotation_dir, phase_to_label, split_folder, mode, batch_size, num_workers=4):


    # if mode == 'train':
    #     split_file = os.path.join(split_folder, '{mode}6.split1.bundle'
    #                                 .format(mode=mode))
    # elif mode == 'val':
    #     split_file = os.path.join(split_folder, '{mode}.split1.bundle'
    #                                 .format(mode=mode))
    # elif mode == 'test':
    #     split_file = os.path.join(split_folder, '{mode}.split1.bundle'
    #                                 .format(mode=mode))
    dataset = VideoFeatureDataset_Cholec80(feature_dir, annotation_dir, phase_to_label, split_folder, mode)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=(mode == 'train'), num_workers=num_workers)
    return dataloader

# Training loop
def train_model(model, train_loader, val_loader, optimizer, num_epochs, device):
    best_f1 = 0
    best_acc = 0
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        loss_per_vid = []
        pred_per_vid, target_per_vid = [], []
        metrics_per_vid = []
        for _, features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            optimizer.zero_grad()

            # Forward pass
            outputs_features, outputs = model(features)
            loss = model.compute_loss(outputs, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            loss_per_vid.append(loss.item())  # Store loss for the current video

# Store predictions and targets for video-wise metrics
            # get the max index in the output tensor as the predicted label
            _, predicted = torch.max(outputs[-1], dim=1)
            pred_per_vid.append(predicted.cpu().numpy())
            target_per_vid.append(labels.cpu().numpy())

        for i in range(len(pred_per_vid)):
            # print("Predicted:", pred_per_vid[i].shape)
            # print("Target:", target_per_vid[i].shape)
            metrics = compute_metrics(pred_per_vid[i], target_per_vid[i], loss_per_vid[i])
            metrics_per_vid.append(metrics)
        
        metrics_avg = {k: np.mean([m[k] for m in metrics_per_vid]) for k in metrics_per_vid[0].keys()}
        
        print(f"Epoch [{epoch + 1}/{num_epochs}] - Loss: {metrics_avg['loss']:.4f}, Frame Accuracy: {metrics_avg['acc_frames']:.4f}, F1: {metrics_avg['f1']:.4f}")
        # Validation step
        if val_loader is not None:
            best_f1, best_acc = validate_model(model, val_loader, device, best_f1, best_acc, experiment_folder)

# Validation function
def validate_model(model, val_loader, device, best_f1, best_acc, experiment_folder):
    model.eval()
    total_loss = 0
    loss_per_vid = []
    pred_per_vid, target_per_vid = [], []
    metrics_per_vid = []
    i = 0

    best_model_path_f1 = os.path.join(experiment_folder, "best_model_f1.pth")
    best_model_path_acc = os.path.join(experiment_folder, "best_model_acc.pth")

    with torch.no_grad():
        for _, features, labels in val_loader:
            i += 1

            features, labels = features.to(device), labels.to(device)

            # Forward pass
            outputs_features, outputs = model(features)
            print("output features shape:", outputs_features[-1].shape)
            # # save the output features to a file
            # np.save(f"output_features_{i}.npy", outputs_features[-1].cpu().numpy())

            # print("Output shape:", outputs[-1].shape)
            # probability = outputs[-1].permute(2,1,0)
            # probability = probability.squeeze(-1)
            # print("Probability shape:", probability.shape)
            # # save the probability tensor to a file
            # # print("Probability shape:", probability.shape)
            # window_size = 15
            # selected_frames_batch, unique_classes = subsample_highest_probability(probability, window_size)
            # # print("Selected frames batch:", selected_frames_batch)
            # print("Unique classes:", unique_classes)
            # # print the unique classes from labels
            # print("Unique classes from labels:")
            # unique_labels = [key for key, _ in groupby(labels)]
            # print(unique_labels)


            loss = model.compute_loss(outputs, labels)
            loss_per_vid.append(loss.item())  # Store loss for the current video
            total_loss += loss.item()
            # get the max index in the output tensor as the predicted label
            _, predicted = torch.max(outputs[-1], dim=1)
            pred_per_vid.append(predicted.cpu().numpy())
            target_per_vid.append(labels.cpu().numpy())
        for i in range(len(pred_per_vid)):
            # print("Predicted:", pred_per_vid[i].shape)
            # print("Target:", target_per_vid[i].shape)
            np.set_printoptions(threshold=np.inf)
            print("Predicted:", pred_per_vid[i][:100])
            # print("Target:", target_per_vid[i][:100])
            metrics = compute_metrics(pred_per_vid[i], target_per_vid[i], loss_per_vid[i])
            metrics_per_vid.append(metrics)
            print("Metrics:", metrics)
        
        metrics_avg = {k: np.mean([m[k] for m in metrics_per_vid]) for k in metrics_per_vid[0].keys()}
        print(f"Validation - Loss: {metrics_avg['loss']:.4f}, Frame Accuracy: {metrics_avg['acc_frames']:.4f}, F1: {metrics_avg['f1']:.4f}")
        # Save the best model based on F1 score
        if metrics_avg['f1'] > best_f1:
            best_f1 = metrics_avg['f1']
            torch.save(model.state_dict(), best_model_path_f1)
            print(f"New best model based on F1 saved with F1: {best_f1:.4f}")

        # Save the best model based on accuracy
        if metrics_avg['acc_frames'] > best_acc:
            best_acc = metrics_avg['acc_frames']
            torch.save(model.state_dict(), best_model_path_acc)
            print(f"New best model based on accuracy saved with Accuracy: {best_acc:.4f}")

    return best_f1, best_acc


def test_model(model, test_loader, device, experiment_folder):
    """
    Test the model using the best F1 and accuracy checkpoints on the test dataset.

    Args:
        model: The model to test.
        test_loader: Test data loader.
        device: Device to run the evaluation on (e.g., 'cuda' or 'cpu').
        best_model_path_f1: Path to the best model based on F1 score.
        best_model_path_acc: Path to the best model based on accuracy.

    Returns:
        None. Prints metrics for both models.
    """
    def evaluate(model, loader):
        model.eval()
        predictions_dict = {}  # Renamed pred_per_vid to predictions_dict
        total_loss = 0
        pred_per_vid, target_per_vid = {}, {}
        loss_per_vid = {}
        metrics_per_vid = {}

        with torch.no_grad():
            for video_name, features, labels in loader:  # Ensure video_name is returned
                 # Extract video_name from tuple (e.g., ('16',) -> '16')
                video_name = str(video_name[0]) if isinstance(video_name, tuple) else str(video_name)
                features, labels = features.to(device), labels.to(device)
                # Forward pass
                _, outputs = model(features)

                # Compute loss
                loss = model.compute_loss(outputs, labels)
                total_loss += loss.item()

                # Get predictions
                _, predicted = torch.max(outputs[-1], dim=1)
                
                # Store results per video
                pred_per_vid[video_name] = predicted.cpu().numpy()
                target_per_vid[video_name] = labels.cpu().numpy()
                loss_per_vid[video_name] = loss.item()

                predictions_dict[video_name] = predicted.cpu().numpy().flatten().tolist()  # Flatten predictions
        
        # Compute metrics per video
        for video_name in pred_per_vid:
            metrics_per_vid[video_name] = compute_metrics(
                pred_per_vid[video_name], target_per_vid[video_name], loss_per_vid[video_name]
            )
            pred_per_vid[video_name] = pred_per_vid[video_name].tolist()
        # Compute overall average metrics
        metrics_avg = {k: np.mean([m[k] for m in metrics_per_vid.values()]) for k in next(iter(metrics_per_vid.values())).keys()}

        # Save predictions to YAML
        yaml_path = os.path.join(experiment_folder, "predictions.yaml")
        with open(yaml_path, "w") as f:
            yaml.dump(predictions_dict, f, default_flow_style=False)
        

        return metrics_avg

    best_model_path_f1 = os.path.join(experiment_folder, "best_model_f1.pth")
    best_model_path_acc = os.path.join(experiment_folder, "best_model_acc.pth")
    # Load and evaluate the best model based on F1 score
    print(f"Loading model from {best_model_path_f1}")
    model.load_state_dict(torch.load(best_model_path_f1, map_location=device))
    model.to(device)
    metrics_f1 = evaluate(model, test_loader)
    print(f"Test Results (Best F1 Model) - Loss: {metrics_f1['loss']:.4f}, "
          f"Frame Accuracy: {metrics_f1['acc_frames']:.4f}, F1: {metrics_f1['f1']:.4f}")

    # Load and evaluate the best model based on accuracy
    print(f"Loading model from {best_model_path_acc}")
    model.load_state_dict(torch.load(best_model_path_acc, map_location=device))
    model.to(device)
    metrics_acc = evaluate(model, test_loader)
    print(f"Test Results (Best Accuracy Model) - Loss: {metrics_acc['loss']:.4f}, "
          f"Frame Accuracy: {metrics_acc['acc_frames']:.4f}, F1: {metrics_acc['f1']:.4f}")

def compute_metrics(predictions, targets, loss):
    # Video-wise metrics
    acc_vid = np.mean([accuracy_score(gt, pred) for gt, pred in zip(targets, predictions)])
    ba_vid = np.mean([balanced_accuracy_score(gt, pred) for gt, pred in zip(targets, predictions)])

    # Frame-wise metrics
    all_predictions = np.concatenate(predictions)
    # print("All predictions shape:", all_predictions.shape)
    all_targets = np.concatenate(targets)
    # print("All targets shape:", all_targets.shape)

    acc_frames = accuracy_score(all_targets, all_predictions)
    p = precision_score(all_targets, all_predictions, average='macro')
    r = recall_score(all_targets, all_predictions, average='macro')
    j = jaccard_score(all_targets, all_predictions, average='macro')
    f1 = f1_score(all_targets, all_predictions, average='macro')

    return {
        "loss": loss / len(all_targets),
        "acc_frames": acc_frames,
        "precision": p,
        "recall": r,
        "jaccard": j,
        "f1": f1,
        "balanced_acc_vid": ba_vid,
        "acc_vid": acc_vid
    }

def set_seed(seed=42):
    random.seed(seed)  # Python random module
    np.random.seed(seed)  # NumPy
    torch.manual_seed(seed)  # PyTorch (CPU)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)  # PyTorch (GPU)
        torch.cuda.manual_seed_all(seed)  # If using multiple GPUs
        torch.backends.cudnn.deterministic = True  # Ensures deterministic behavior
        torch.backends.cudnn.benchmark = False  # Disables auto-tuner for deterministic results

# Create an experiment folder with date
def create_experiment_folder(base_dir, experiment_name):
    # Get the current date and time in the format YYYYMMDD_HHMMSS
    timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    # Combine the timestamp with the experiment name
    experiment_folder = os.path.join(base_dir, f"{timestamp_str}_{experiment_name}")
    os.makedirs(experiment_folder, exist_ok=True)
    return experiment_folder

# Example usage
if __name__ == "__main__":
    set_seed(20000313)

    base_output_dir = "../TemporalOutput"
    experiment_name = ""
    experiment_folder = create_experiment_folder(base_output_dir, experiment_name)


    feature_dir = ""

    annotation_dir = "/projects/0/prjs0797/Cholec80/phase_annotations"
    split_folder = "/projects/0/prjs0797/Cholec80/splits"
    phase_map = {
				'1':0,
				'2':1,
				'3':2,
				'4':3,
				'5':4,
				'6':5,
				'7':6
			}

    train_loader = get_dataloaders(feature_dir, annotation_dir, phase_map, split_folder, mode='train', batch_size=1)
    val_loader = get_dataloaders(feature_dir, annotation_dir, phase_map, split_folder, mode='val', batch_size=1)
    test_loader = get_dataloaders(feature_dir, annotation_dir, phase_map, split_folder, mode='test', batch_size=1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MSTCN(f_dim=768, out_features=7, stages=2, layers=9, f_maps=64, causal_conv=True)
    model.to(device)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.007, momentum=0.9) 

    train_model(model, train_loader, val_loader, optimizer, num_epochs=150, device=device)
    test_model(model, test_loader, device, experiment_folder)



