import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from torch.amp import autocast

class PrototypeTripletLoss(nn.Module):
    def __init__(self, cfg, feature_dim):
        super().__init__()
        self.num_classes = cfg.MODEL.NUM_CLASSES
        self.feature_dim = feature_dim
        
        # Initialize prototypes with zeros (will be replaced)
        self.register_buffer('prototypes', torch.zeros(self.num_classes, feature_dim))
        self.register_buffer('class_counts', torch.zeros(self.num_classes))

        self.triplet_loss_fn = torch.nn.TripletMarginLoss(margin=cfg.TRAIN.TRIPLET_MARGIN, p=2, eps=1e-7)

        self.temperature = 1.0  # Temperature scaling for distance logits
        self.momentum = 0.9  # EMA momentum for updating prototypes
        self.confidence_thresh = 0.5  # Threshold for pseudo-label confidence
        selected_classes = [0,1,2,3,4,5,6]
        self.selected_classes = torch.tensor(selected_classes, dtype=torch.long) if selected_classes else torch.arange(self.num_classes)

    def init_prototypes(self, model, labeled_loader, device):
        """Initialize prototypes using supervised warm-up model
        prototypes: (num_classes, feature_dim)
        """
        
        model.eval()
        
        # Ensure prototypes and class counts are on the correct device
        self.prototypes = self.prototypes.to(device)
        self.class_counts = self.class_counts.to(device)
        self.prototypes.zero_()
        self.class_counts.zero_()

        with torch.no_grad():
            for batch in tqdm(labeled_loader, desc='Initializing prototypes'):
                inputs, labels, _, meta = batch
                inputs = inputs.to(device)
                features = model.forward_features(inputs).to(device)
                
                # Update class-wise sums and counts 
                for c in range(self.num_classes):
                    mask = (labels == c).to(device)
                    if mask.sum() > 0:
                        self.prototypes[c] += features[mask].sum(dim=0)
                        self.class_counts[c] += mask.sum().item()

        # Normalize to get mean prototypes
        for c in range(self.num_classes):
            if self.class_counts[c] > 0:
                self.prototypes[c] /= self.class_counts[c]
        
        # **L2 Normalize the prototypes** to unit vectors
        self.prototypes = torch.nn.functional.normalize(self.prototypes, p=2, dim=1)

        print("Prototypes initialized with supervised features!")
        print("Class counts:", self.class_counts)
        print("Prototype shape:", self.prototypes.shape)
        return self
    
    @torch.no_grad()
    def update_prototypes(self, features, labels):
        """
        Update prototypes using EMA from labeled and selected unlabeled samples.
        :param features: (batch_size, feature_dim) - feature embeddings
        :param labels: (batch_size,) - assigned or true labels (filtered for unlabeled)
        """
        updated_prototypes = self.prototypes.clone()  # Clone to avoid in-place modifications
        for i in range(features.size(0)):
            cls = labels[i].item()
            updated_prototypes[cls] = (
                self.momentum * updated_prototypes[cls] + (1 - self.momentum) * features[i]
            )
        
        self.prototypes.copy_(updated_prototypes)  # Assign new values without breaking autograd

    def compute_loss_triplet_margin(self, labeled_features, labeled_classes, unlabeled_features):
        """
        Compute triplet loss separately for labeled and filtered unlabeled samples.
        :param labeled_features: (batch_size, feature_dim) - labeled feature embeddings
        :param labeled_classes: (batch_size,) - true labels
        :param unlabeled_features: (batch_size, feature_dim) - unlabeled feature embeddings
        :return: (labeled triplet loss, unlabeled triplet loss, total loss, filtered_features, filtered_pseudo_labels)
        """
        with autocast(device_type='cuda'):
            # === Labeled Data Triplet Loss (Using Top-k Negatives) ===
            labeled_distances = torch.cdist(labeled_features, self.prototypes, p=2)
            labeled_positive = self.prototypes[labeled_classes]  # (batch_size, feature_dim)

            # Mask out the positive class distances
            labeled_distances = labeled_distances.clone()  # Avoid in-place modification
            batch_indices = torch.arange(labeled_features.size(0), device=labeled_features.device)
            labeled_distances[batch_indices, labeled_classes] = float('inf')

            # Get the top-k closest negatives
            k = 3  # Adjust based on dataset
            topk_neg_indices = torch.topk(labeled_distances, k, dim=1, largest=False).indices  # (batch_size, k)
            topk_negatives = self.prototypes[topk_neg_indices]  # (batch_size, k, feature_dim)

            # Compute weights: inverse of distances
            topk_distances = torch.gather(labeled_distances, 1, topk_neg_indices)  # (batch_size, k)
            weights = 1 / (topk_distances + 1e-6)  # Avoid division by zero
            weights /= weights.sum(dim=1, keepdim=True)  # Normalize weights

            # Compute weighted average of the top-k negative prototypes
            labeled_negative = (weights.unsqueeze(-1) * topk_negatives).sum(dim=1)  # (batch_size, feature_dim)

            # Compute triplet loss
            labeled_triplet_loss = self.triplet_loss_fn(labeled_features, labeled_positive, labeled_negative)

            # === Pseudo-Labeling for Unlabeled Data ===
            unlabeled_distances = torch.cdist(unlabeled_features, self.prototypes, p=2)
            min_distances, pseudo_labels = unlabeled_distances.min(dim=1)  # (batch_size,)

            # Compute confidence scores (normalize to [0,1])
            confidences = 1.0 / (1.0 + min_distances)

            # Convert selected_classes to tensor if needed
            selected_classes = self.selected_classes.to(pseudo_labels.device)

            # Filter pseudo-labels: keep only high-confidence samples from selected classes
            confidence_mask = confidences > self.confidence_thresh
            class_mask = torch.isin(pseudo_labels, selected_classes)
            valid_mask = confidence_mask & class_mask  # Use bitwise AND

            # Get filtered pseudo-labels and corresponding features
            filtered_pseudo_labels = pseudo_labels[valid_mask]
            filtered_features = unlabeled_features[valid_mask]

            # === Compute Triplet Loss for Unlabeled Data ===
            if filtered_features.size(0) > 0:
                # Number of hard negatives to consider
                k = 3  # Adjust this based on your dataset and performance

                # Compute unlabeled positives
                unlabeled_positive = self.prototypes[filtered_pseudo_labels]  # (filtered_batch, feature_dim)

                # Filtered distances
                unlabeled_distances = unlabeled_distances.clone()  # Ensure it's not inplace
                filtered_unlabeled_distances = unlabeled_distances[valid_mask]

                # Mask out the positive class distances by setting them to infinity
                batch_indices = torch.arange(filtered_features.size(0), device=filtered_features.device)
                filtered_unlabeled_distances[batch_indices, filtered_pseudo_labels] = float('inf')

                # Get the indices of the top-k closest negatives (hardest ones)
                topk_neg_indices = torch.topk(filtered_unlabeled_distances, k, dim=1, largest=False).indices

                # Gather the top-k negative prototypes
                topk_negatives = self.prototypes[topk_neg_indices]  # (filtered_batch, k, feature_dim)

                # Compute weights: inverse of distances
                topk_distances = torch.gather(filtered_unlabeled_distances, 1, topk_neg_indices)
                weights = 1 / (topk_distances + 1e-6)

                # Normalize weights so they sum to 1
                weights /= weights.sum(dim=1, keepdim=True)

                # Compute weighted average of the top-k negative prototypes
                unlabeled_negative = (weights.unsqueeze(-1) * topk_negatives).sum(dim=1)

                # Compute the triplet loss
                unlabeled_triplet_loss = self.triplet_loss_fn(filtered_features, unlabeled_positive, unlabeled_negative)
            else:
                unlabeled_triplet_loss = torch.tensor(0.0, device=labeled_features.device)

            # Total loss = labeled loss + unlabeled loss
            total_loss = labeled_triplet_loss + unlabeled_triplet_loss

        # Return filtered features and pseudo-labels so they can be used for updating prototypes outside
        return labeled_triplet_loss, unlabeled_triplet_loss, total_loss, filtered_features, filtered_pseudo_labels
    
    def compute_loss_triplet_margin_with_mask(self, labeled_features, labeled_classes, unlabeled_features, confidence_mask, pseudo_labels):
        with autocast(device_type='cuda'):
            # === Labeled Data Triplet Loss (Using Top-k Negatives) ===
            labeled_distances = torch.cdist(labeled_features, self.prototypes, p=2) # (batch_size, num_classes)
            labeled_positive = self.prototypes[labeled_classes]  # (batch_size, feature_dim)

            # Mask out the positive class distances
            labeled_distances = labeled_distances.clone()  # Avoid in-place modification
            batch_indices = torch.arange(labeled_features.size(0), device=labeled_features.device)
            labeled_distances[batch_indices, labeled_classes] = float('inf')

            # Get the top-k closest negatives
            k = 3  # Adjust based on dataset
            topk_neg_indices = torch.topk(labeled_distances, k, dim=1, largest=False).indices  # (batch_size, k)
            topk_negatives = self.prototypes[topk_neg_indices]  # (batch_size, k, feature_dim)

            # Compute weights: inverse of distances
            topk_distances = torch.gather(labeled_distances, 1, topk_neg_indices)  # (batch_size, k)
            weights = 1 / (topk_distances + 1e-6)  # Avoid division by zero
            weights /= weights.sum(dim=1, keepdim=True)  # Normalize weights

            # Compute weighted average of the top-k negative prototypes
            labeled_negative = (weights.unsqueeze(-1) * topk_negatives).sum(dim=1)  # (batch_size, feature_dim)

            # Compute triplet loss
            labeled_triplet_loss = self.triplet_loss_fn(labeled_features, labeled_positive, labeled_negative)

            # === Pseudo-Labeling for Unlabeled Data ===
            unlabeled_distances = torch.cdist(unlabeled_features, self.prototypes, p=2)
            # min_distances, pseudo_labels = unlabeled_distances.min(dim=1)  # (batch_size,)
            max_probs, targets_u = torch.max(pseudo_labels, dim=-1)
            # print(pseudo_labels)
            # print(targets_u)
            # Convert selected_classes to tensor if needed
            selected_classes = self.selected_classes.to(pseudo_labels.device)

            # Filter pseudo-labels: keep only high-confidence samples from selected classes
            confidence_mask = confidence_mask.bool()
            # print(confidence_mask)
            class_mask = torch.isin(targets_u, selected_classes)
            # print(class_mask)
            valid_mask = confidence_mask & class_mask  # Use bitwise AND
            # print(valid_mask)

            # Get filtered pseudo-labels and corresponding features
            filtered_pseudo_labels = targets_u[valid_mask]
            filtered_features = unlabeled_features[valid_mask]

            # === Compute Triplet Loss for Unlabeled Data ===
            if filtered_features.size(0) > 0:
                # Number of hard negatives to consider
                k = 3  # Adjust this based on your dataset and performance

                # Compute unlabeled positives
                unlabeled_positive = self.prototypes[filtered_pseudo_labels]  # (filtered_batch, feature_dim)

                # Filtered distances
                unlabeled_distances = unlabeled_distances.clone()  # Ensure it's not inplace
                filtered_unlabeled_distances = unlabeled_distances[valid_mask]

                # Mask out the positive class distances by setting them to infinity
                batch_indices = torch.arange(filtered_features.size(0), device=filtered_features.device)
                filtered_unlabeled_distances[batch_indices, filtered_pseudo_labels] = float('inf')

                # Get the indices of the top-k closest negatives (hardest ones)
                topk_neg_indices = torch.topk(filtered_unlabeled_distances, k, dim=1, largest=False).indices

                # Gather the top-k negative prototypes
                topk_negatives = self.prototypes[topk_neg_indices]  # (filtered_batch, k, feature_dim)

                # Compute weights: inverse of distances
                topk_distances = torch.gather(filtered_unlabeled_distances, 1, topk_neg_indices)
                weights = 1 / (topk_distances + 1e-6)

                # Normalize weights so they sum to 1
                weights /= weights.sum(dim=1, keepdim=True)

                # Compute weighted average of the top-k negative prototypes
                unlabeled_negative = (weights.unsqueeze(-1) * topk_negatives).sum(dim=1)

                # Compute the triplet loss
                unlabeled_triplet_loss = self.triplet_loss_fn(filtered_features, unlabeled_positive, unlabeled_negative)

            else:
                unlabeled_triplet_loss = torch.tensor(0.0, device=labeled_features.device)

            # Total loss = labeled loss + unlabeled loss
            total_loss = labeled_triplet_loss + unlabeled_triplet_loss

        # Return filtered features and pseudo-labels so they can be used for updating prototypes outside
        return labeled_triplet_loss, unlabeled_triplet_loss, total_loss, filtered_features, filtered_pseudo_labels

    def compute_loss_distance_ce_triplet(self, labeled_features, labeled_classes, unlabeled_features, confidence_mask, pseudo_labels):
        """
        Compute triplet loss separately for labeled and filtered unlabeled samples.
        :param labeled_features: (batch_size, feature_dim) - labeled feature embeddings
        :param labeled_classes: (batch_size,) - true labels
        :param unlabeled_features: (batch_size, feature_dim) - unlabeled feature embeddings
        :return: (labeled triplet loss, unlabeled triplet loss, total loss, filtered_features, filtered_pseudo_labels)
        """
        with autocast(device_type='cuda'):
            # === Labeled Data Triplet Loss (Using Top-k Negatives) ===
            labeled_distances = torch.cdist(labeled_features, self.prototypes, p=2) # (batch_size, num_classes)
            labeled_positive = self.prototypes[labeled_classes]  # (batch_size, feature_dim)

            # Mask out the positive class distances
            labeled_distances = labeled_distances.clone()  # Avoid in-place modification
            batch_indices = torch.arange(labeled_features.size(0), device=labeled_features.device)
            labeled_distances[batch_indices, labeled_classes] = float('inf')

            # Get the top-k closest negatives
            k = 3  # Adjust based on dataset
            topk_neg_indices = torch.topk(labeled_distances, k, dim=1, largest=False).indices  # (batch_size, k)
            topk_negatives = self.prototypes[topk_neg_indices]  # (batch_size, k, feature_dim)

            # Compute weights: inverse of distances
            topk_distances = torch.gather(labeled_distances, 1, topk_neg_indices)  # (batch_size, k)
            weights = 1 / (topk_distances + 1e-6)  # Avoid division by zero
            weights /= weights.sum(dim=1, keepdim=True)  # Normalize weights

            # Compute weighted average of the top-k negative prototypes
            labeled_negative = (weights.unsqueeze(-1) * topk_negatives).sum(dim=1)  # (batch_size, feature_dim)

            # Compute triplet loss
            labeled_triplet_loss = self.triplet_loss_fn(labeled_features, labeled_positive, labeled_negative)

            scaled_distances = -labeled_distances / self.temperature
            log_probs = F.log_softmax(scaled_distances, dim=1).clamp(min=-100, max=100)
            labeled_distance_ce_loss = -log_probs[torch.arange(len(labeled_classes)), labeled_classes].mean()

            # === Pseudo-Labeling for Unlabeled Data ===
            unlabeled_distances = torch.cdist(unlabeled_features, self.prototypes, p=2)
            # min_distances, pseudo_labels = unlabeled_distances.min(dim=1)  # (batch_size,)
            max_probs, targets_u = torch.max(pseudo_labels, dim=-1)
            print(pseudo_labels)
            print(targets_u)
            # Convert selected_classes to tensor if needed
            selected_classes = self.selected_classes.to(pseudo_labels.device)

            # Filter pseudo-labels: keep only high-confidence samples from selected classes
            confidence_mask = confidence_mask.bool()
            print(confidence_mask)
            class_mask = torch.isin(targets_u, selected_classes)
            print(class_mask)
            valid_mask = confidence_mask & class_mask  # Use bitwise AND
            print(valid_mask)

            # Get filtered pseudo-labels and corresponding features
            filtered_pseudo_labels = targets_u[valid_mask]
            filtered_features = unlabeled_features[valid_mask]

            # === Compute Triplet Loss for Unlabeled Data ===
            if filtered_features.size(0) > 0:
                # Number of hard negatives to consider
                k = 3  # Adjust this based on your dataset and performance

                # Compute unlabeled positives
                unlabeled_positive = self.prototypes[filtered_pseudo_labels]  # (filtered_batch, feature_dim)

                # Filtered distances
                unlabeled_distances = unlabeled_distances.clone()  # Ensure it's not inplace
                filtered_unlabeled_distances = unlabeled_distances[valid_mask]

                # Mask out the positive class distances by setting them to infinity
                batch_indices = torch.arange(filtered_features.size(0), device=filtered_features.device)
                filtered_unlabeled_distances[batch_indices, filtered_pseudo_labels] = float('inf')

                # Get the indices of the top-k closest negatives (hardest ones)
                topk_neg_indices = torch.topk(filtered_unlabeled_distances, k, dim=1, largest=False).indices

                # Gather the top-k negative prototypes
                topk_negatives = self.prototypes[topk_neg_indices]  # (filtered_batch, k, feature_dim)

                # Compute weights: inverse of distances
                topk_distances = torch.gather(filtered_unlabeled_distances, 1, topk_neg_indices)
                weights = 1 / (topk_distances + 1e-6)

                # Normalize weights so they sum to 1
                weights /= weights.sum(dim=1, keepdim=True)

                # Compute weighted average of the top-k negative prototypes
                unlabeled_negative = (weights.unsqueeze(-1) * topk_negatives).sum(dim=1)

                # Compute the triplet loss
                unlabeled_triplet_loss = self.triplet_loss_fn(filtered_features, unlabeled_positive, unlabeled_negative)

                scaled_distances = -filtered_unlabeled_distances / self.temperature
                log_probs = F.log_softmax(scaled_distances, dim=1).clamp(min=-100, max=100)
                unlabeled_distance_ce_loss = -log_probs[torch.arange(len(filtered_pseudo_labels)), filtered_pseudo_labels].mean()
            else:
                unlabeled_triplet_loss = torch.tensor(0.0, device=labeled_features.device)
                unlabeled_distance_ce_loss = torch.tensor(0.0, device=labeled_features.device)

            # Total loss = labeled loss + unlabeled loss
            total_loss = labeled_triplet_loss + unlabeled_triplet_loss + labeled_distance_ce_loss + unlabeled_distance_ce_loss

        # Return filtered features and pseudo-labels so they can be used for updating prototypes outside
        return labeled_triplet_loss, unlabeled_triplet_loss, labeled_distance_ce_loss, unlabeled_distance_ce_loss, total_loss, filtered_features, filtered_pseudo_labels
    

            