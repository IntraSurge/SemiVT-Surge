# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

"""Train a video classification model."""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pprint
import torch
import torch.nn.functional as F
from fvcore.nn.precise_bn import get_bn_modules, update_bn_stats
import random

import timesformer.models.losses as losses
import timesformer.models.optimizer as optim
import timesformer.utils.checkpoint as cu
import timesformer.utils.distributed as du
import timesformer.utils.logging as logging
import timesformer.utils.metrics as metrics
import timesformer.utils.misc as misc
import timesformer.visualization.tensorboard_vis as tb
from timesformer.datasets import loader
from timesformer.models import build_model
from timesformer.utils.meters import TrainMeter, ValMeter, UnlabelMeter
from timesformer.utils.multigrid import MultigridSchedule
from timesformer.utils.ema import ModelEma, ModelEmaV2

from timm.data import Mixup
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy

logger = logging.get_logger(__name__)

import torch
import yaml
import shutil
from torch.utils.data import Dataset, DataLoader, ConcatDataset

from argparse import Namespace
from timesformer.phase_datasets.phase.Cholec80_phase import PhaseDataset_Cholec80
from timesformer.phase_datasets.phase.Cholec80_phase_triplet import PhaseDataset_Cholec80_triplet
from timesformer.phase_datasets.phase.Cholec80_phase_unlabelled import PhaseDataset_Cholec80_unlabelled

from main.prototype_Cholec80 import PrototypeTripletLoss
from torch.amp import autocast


def compute_contrastive_loss(x1, x2, label, margin=0.3, mask=None):
    """
    Contrastive loss function with masking, only considering active positions in the mask.

    Args:
        x1 (Tensor): Feature vectors of set 1.
        x2 (Tensor): Feature vectors of set 2.
        label (Tensor): Binary labels (1 for similar, 0 for dissimilar).
        margin (float): Margin for the contrastive loss.
        mask (Tensor, optional): Binary mask (1 to include, 0 to exclude). Shape should match label.

    Returns:
        Tensor: Mean loss considering only masked positions.
    """
    # Calculate the Euclidean distance between the feature vectors
    euclidean_distance = F.pairwise_distance(x1, x2)
    
    # Calculate loss for each pair
    loss = (label * torch.pow(euclidean_distance, 2)) + \
           ((1 - label) * torch.pow(torch.clamp(margin - euclidean_distance, min=0.0), 2))
    
    # Apply the mask if provided
    if mask is not None:
        loss = loss * mask  # Exclude masked-out losses
        active_elements = mask.sum()  # Count of active positions in the mask
        if active_elements > 0:
            return loss.sum() / active_elements  # Mean of unmasked losses
        else:
            return torch.tensor(0.0, device=loss.device)  # Handle case where mask is all zeros

    # If no mask is provided, return the regular mean
    return loss.mean()

# Define a simple dummy labeled dataset for testing
class DummyVideoDataset(Dataset):
    def __init__(self, num_samples=100, num_frames=8, channels=3, height=224, width=224, num_classes=13, labeled=True):
        self.num_samples = num_samples
        self.num_frames = num_frames
        self.channels = channels
        self.height = height
        self.width = width
        self.num_classes = num_classes
        self.labeled = labeled
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # Create a random video tensor (B, C, T, H, W)
        video = torch.randn(self.channels, self.num_frames, self.height, self.width)
        if self.labeled:
            # Create a random label
            label = torch.randint(0, self.num_classes, (1,))
            # TODO:check
            return video, label.item(), idx, {}
        else:
            # label = torch.tensor(-1)
            # For unlabeled data, return weak and strong augmentations
            return video, video, idx, {}

# Function to construct dummy DataLoader
def construct_dummy_loader(batch_size=4, num_samples=10, labeled=True):
    dataset = DummyVideoDataset(num_samples=num_samples, labeled=labeled)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    return dataloader




class TubeMasking:
    def __init__(self, input_size, mask_ratio):
        self.frames, self.height, self.width = input_size
        self.num_patches_per_frame =  self.height * self.width
        self.total_patches = self.frames * self.num_patches_per_frame
        self.num_masks_per_frame = int(mask_ratio * self.num_patches_per_frame)
        self.total_masks = self.frames * self.num_masks_per_frame

    def __repr__(self):
        repr_str = "Maks: total patches {}, mask patches {}".format(
            self.total_patches, self.total_masks
        )
        return repr_str

    def tubemask(self):
        mask_per_frame = np.hstack([
            np.zeros(self.num_patches_per_frame - self.num_masks_per_frame),
            np.ones(self.num_masks_per_frame),
        ])
        np.random.shuffle(mask_per_frame)
        mask = np.tile(mask_per_frame, (self.frames,1))
        return mask




def train_epoch(
    train_loader, model, optimizer, train_meter, cur_epoch, cfg, writer=None
):
    """
    Perform the video training for one epoch.
    Args:
        train_loader (loader): video training loader.
        model (model): the video model to train.
        optimizer (optim): the optimizer to perform optimization on the model's
            parameters.
        train_meter (TrainMeter): training meters to log the training performance.
        cur_epoch (int): current epoch of training.
        cfg (CfgNode): configs. Details can be found in
            slowfast/config/defaults.py
        writer (TensorboardWriter, optional): TensorboardWriter object
            to writer Tensorboard log.
    """
    # Enable train mode.
    model.train()
    train_meter.iter_tic()
    data_size = len(train_loader)

    cur_global_batch_size = cfg.NUM_SHARDS * cfg.TRAIN.BATCH_SIZE
    num_iters = cfg.GLOBAL_BATCH_SIZE // cur_global_batch_size
    print("num_iters", num_iters)
    for cur_iter, (inputs, labels, positive_buffer, positive_buffer_label, negative_buffer, negative_buffer_label, meta, meta_positive, meta_negative) in enumerate(train_loader):
        # Transfer the data to the current GPU device.
        if cfg.NUM_GPUS:
            if isinstance(inputs, (list,)):
                for i in range(len(inputs)):
                    inputs[i] = inputs[i].cuda(non_blocking=True)
            else:
                inputs = inputs.cuda(non_blocking=True)
            labels = labels.cuda()

            # move everything to cuda
            positive_buffer = positive_buffer.cuda(non_blocking=True)
            positive_buffer_label = positive_buffer_label.cuda(non_blocking=True)
            negative_buffer = negative_buffer.cuda(non_blocking=True)
            negative_buffer_label = negative_buffer_label.cuda(non_blocking=True)


            # for key, val in meta.items():
            #     if isinstance(val, (list,)):
            #         for i in range(len(val)):
            #             val[i] = val[i].cuda(non_blocking=True)
            #     else:
            #         meta[key] = val.cuda(non_blocking=True)

        # Update the learning rate.
        lr = optim.get_epoch_lr(cur_epoch + float(cur_iter) / data_size, cfg)
        optim.set_lr(optimizer, lr)

        train_meter.data_toc()


        loss_fun = losses.get_loss_func(cfg.MODEL.LOSS_FUNC)(reduction="mean")
        triplet_loss = torch.nn.TripletMarginLoss(margin=cfg.TRAIN.TRIPLET_MARGIN, p=2, eps=1e-7)

        preds = model(inputs)

        # compute positive and negative for triplet loss
        features = model.forward_features(inputs)
        # print("features", features.shape)
        positive_features = model.forward_features(positive_buffer)
        negative_features = model.forward_features(negative_buffer)
        # normalize all features
        features = F.normalize(features, p=2, dim=1)
        positive_features = F.normalize(positive_features, p=2, dim=1)
        negative_features = F.normalize(negative_features, p=2, dim=1)
        triplet_loss = triplet_loss(features, positive_features, negative_features)

        supervised_loss = loss_fun(preds, labels)
        # Compute the loss.
        loss = supervised_loss + triplet_loss
        # print("supervised_loss", supervised_loss)
        # print("triplet_loss", triplet_loss)

        # check Nan Loss.
        misc.check_nan_losses(loss)

        if cur_global_batch_size >= cfg.GLOBAL_BATCH_SIZE:
            # Perform the backward pass.
            optimizer.zero_grad()
            loss.backward()
            # Update the parameters.
            optimizer.step()
        else:
            if cur_iter == 0:
                optimizer.zero_grad()
            loss.backward()
            if (cur_iter + 1) % num_iters == 0:
                for p in model.parameters():
                    p.grad /= num_iters
                optimizer.step()
                optimizer.zero_grad()

        if cfg.DETECTION.ENABLE:
            if cfg.NUM_GPUS > 1:
                loss = du.all_reduce([loss])[0]
            loss = loss.item()

            # Update and log stats.
            train_meter.update_stats(None, None, None, loss, lr)
            # write to tensorboard format if available.
            if writer is not None:
                writer.add_scalars(
                    {"Train/loss": loss, "Train/lr": lr},
                    global_step=data_size * cur_epoch + cur_iter,
                )

        else:
            top1_err, top5_err = None, None
            if cfg.DATA.MULTI_LABEL:
                # Gather all the predictions across all the devices.
                if cfg.NUM_GPUS > 1:
                    [loss] = du.all_reduce([loss])
                loss = loss.item()
            else:
                # Compute the errors.
                num_topks_correct = metrics.topks_correct(preds, labels, (1, 5))
                top1_err, top5_err = [
                    (1.0 - x / preds.size(0)) * 100.0 for x in num_topks_correct
                ]
                # Gather all the predictions across all the devices.
                if cfg.NUM_GPUS > 1:
                    loss, top1_err, top5_err = du.all_reduce(
                        [loss, top1_err, top5_err]
                    )

                # Copy the stats from GPU to CPU (sync point).
                loss, top1_err, top5_err = (
                    loss.item(),
                    top1_err.item(),
                    top5_err.item(),
                )

            # Update and log stats.
            train_meter.update_stats(
                top1_err,
                top5_err,
                loss,
                lr,
                inputs[0].size(0)
                * max(
                    cfg.NUM_GPUS, 1
                ),  # If running  on CPU (cfg.NUM_GPUS == 1), use 1 to represent 1 CPU.
            )
            # write to tensorboard format if available.
            if writer is not None:
                writer.add_scalars(
                    {
                        "Train/loss": loss,
                        "Train/lr": lr,
                        "Train/Top1_err": top1_err,
                        "Train/Top5_err": top5_err,
                    },
                    global_step=data_size * cur_epoch + cur_iter,
                )

        train_meter.iter_toc()  # measure allreduce for this meter
        train_meter.log_iter_stats(cur_epoch, cur_iter)
        train_meter.iter_tic()

    # Log epoch stats.
    train_meter.log_epoch_stats(cur_epoch)
    train_meter.reset()


def getidx(num):
    all = range(num_frames)
    lis = sorted(random.sample(range(num_frames), num))
    ret = []
    for i in range(len(lis)):
        if i == 0:
            for j in range(lis[i]):
                ret.append(lis[i])
        if i+1 < len(lis):
            if lis[i] +1 == lis[i+1]:
                ret.append(lis[i])
            else:
                start = lis[i]
                end = lis[i+1]
                mid = random.randint(start, end)
                for j in range(start, mid):
                    ret.append(start)
                for j in range(mid, end):
                    ret.append(end)
        if i+1 == len(lis):
            for j in range(lis[i], len(all)):
                ret.append(lis[i])
    return ret

def temporal_aug(strong):
    strong_temporal = strong
    randint = np.random.randint(0, 3)
    if randint == 0:
        new = getidx(2)
        strong_temporal[:, :, 0:num_frames, :, :] = strong[:, :, new, :, :]
    elif randint == 1:
        new = getidx(4)
        strong_temporal[:, :, 0:num_frames, :, :] = strong[:, :, new, :, :]
    return strong_temporal

def ssl_train_epoch(
    train_loader, unlabel_loader, model, model_ema, optimizer, unlabel_meter, cur_epoch, cfg, writer=None, proto_triplet=None):
    """
    Perform the video training for one epoch.
    Args:
        train_loader (loader): video training loader.
        model (model): the video model to train.
        optimizer (optim): the optimizer to perform optimization on the model's
            parameters.
        train_meter (TrainMeter): training meters to log the training performance.
        cur_epoch (int): current epoch of training.
        cfg (CfgNode): configs. Details can be found in
            slowfast/config/defaults.py
        writer (TensorboardWriter, optional): TensorboardWriter object
            to writer Tensorboard log.
    """
    # Enable train mode.
    model.train()
    unlabel_meter.iter_tic()
    data_size = len(train_loader)

    cur_global_batch_size = cfg.NUM_SHARDS * cfg.TRAIN.BATCH_SIZE
    num_iters = cfg.GLOBAL_BATCH_SIZE // cur_global_batch_size

    label_iter = iter(train_loader)
    for cur_iter, (inputs, labels, positive_buffer, positive_buffer_label, negative_buffer, negative_buffer_label, meta, meta_positive, meta_negative) in enumerate(train_loader):
        try:
            # weak, strong, _, _, _ = unlabel_iter.__next__()
            weak, strong, idx_unlabel , meta_unlabel = unlabel_iter.__next__()
        except:
            # The unlabel_iter is re-initialized in the except block to ensure that unlabeled data is recycled when the unlabel_loader is exhausted. 
            unlabel_iter = iter(unlabel_loader)
            # weak, strong, _, _, _ = unlabel_iter.__next__()
            weak, strong, idx_unlabel , meta_unlabel = unlabel_iter.__next__()
        if cfg.NUM_GPUS:
            if isinstance(weak,(list,)):
                for i in range(len(weak)):
                    weak[i] = weak[i].cuda(non_blocking=True)
                    strong[i] = strong[i].cuda(non_blocking=True)
            else:
                weak = weak.cuda(non_blocking = True)
                strong = strong.cuda(non_blocking=True)

            if isinstance(inputs, (list,)):
                for i in range(len(inputs)):
                    inputs[i] = inputs[i].cuda(non_blocking=True)
            else:
                inputs = inputs.cuda(non_blocking=True)

            labels = labels.cuda(non_blocking=True)
            # for key, val in meta.items():
            #     if isinstance(val, (list,)):
            #         for i in range(len(val)):
            #             val[i] = val[i].cuda(non_blocking=True)
            #     else:
            #         meta[key] = val.cuda(non_blocking=True)
            # move everything to cuda
            positive_buffer = positive_buffer.cuda(non_blocking=True)
            positive_buffer_label = positive_buffer_label.cuda(non_blocking=True)
            negative_buffer = negative_buffer.cuda(non_blocking=True)
            negative_buffer_label = negative_buffer_label.cuda(non_blocking=True)

        # Update the learning rate.
        lr = optim.get_epoch_lr(cur_epoch + float(cur_iter) / data_size, cfg)
        optim.set_lr(optimizer, lr)
        unlabel_meter.data_toc()
        loss_fun = losses.get_loss_func(cfg.MODEL.LOSS_FUNC)(reduction="mean")
        loss_unlabel = torch.nn.CrossEntropyLoss(reduction="none")
        loss_l2 = torch.nn.MSELoss(reduction="none")

        if cfg.DETECTION.ENABLE:
            preds = model(inputs, meta["boxes"])
        else:
            preds = model(inputs)
        strong_temporal = temporal_aug(strong)
        # TODO: check why float() is used here
        if cfg.SOLVER.FP16:
            strong = strong.to(torch.float16)
        # strong = strong.float()
        strong = F.dropout2d(strong, 0.2)
        student = model(strong)

        model.eval()
        with torch.no_grad():
            if model_ema:
                teacher = model_ema.module(weak).detach()
            else:
                teacher = model(weak).detach()
        model.train()
        # Set the appropriate data type
        dtype = torch.float16 if cfg.SOLVER.FP16 else torch.float32

        # -----tube masking------
        # idx = torch.randperm(strong.size(0))
        # strong_resort = strong_temporal[idx,:]
        # # TODO: check why concatentaion??
        # strong = torch.cat([strong, strong_resort], dim=0) 
        # # strong = strong_resort 


        # # Adjust all variables to match the data type
        # mask_ratio = np.random.beta(cfg.TRAIN.BETA, cfg.TRAIN.BETA)
        # tube = TubeMasking(input_size=window_size, mask_ratio=mask_ratio)
        # tubemask = tube.tubemask()
        # tubemask = tubemask[None].repeat(teacher.size(0), axis=0)
        # tubemask = torch.Tensor(tubemask).to(dtype=dtype, device=teacher.device)

        # # Ensure strong has the correct dtype
        # strong = strong.to(dtype=dtype, device=teacher.device)
        
        # # Pass inputs to the model
        # student_mix = model(strong, tubemask)
        # ------------------------------------------------


        # Initialize pseudo with the correct dtype and device
        pseudo = torch.zeros(teacher.size(0), teacher.size(-1), dtype=dtype, device=teacher.device)

        temperature = 2
        # Compute pseudo label and masks
        pseudo_label = torch.softmax(teacher / temperature, dim=-1)
        # print teacher output, argmax
        teacher_class = teacher.argmax(dim=1)
        # print('teacher_class', teacher_class)
        max_probs, targets_u = torch.max(pseudo_label, dim=-1)
        # print("max_probs", max_probs)
        # print("targets_u", targets_u)
        mask = max_probs.ge(cfg.TRAIN.DELTA).to(dtype=dtype)

        # -----dealing with labels for tube masking------
        # pseudo_label2 = pseudo_label[idx, :]
        # max_probs2, _ = torch.max(pseudo_label2, dim=-1)
        # mask2 = max_probs2.ge(cfg.TRAIN.DELTA).to(dtype=dtype)

        # # Compute the mixed mask
        # mask_mix = mask_ratio * mask + (1 - mask_ratio) * mask2
        # for i in range(teacher.size(0)):
        #     if mask[i] > 0:
        #         pseudo[i][targets_u[i]] = 1
        #     else:
        #         pseudo[i] = pseudo_label[i]
        # y_1 = pseudo
        # y_2 = pseudo[idx,:]
        # y_label = mask_ratio * y_1 + (1-mask_ratio) * y_2
        
        # loss_mix = (torch.mean(loss_l2(student_mix, y_label), dim=1)*mask_mix).mean()
        # ------------------------------------------------


        loss_un = (loss_unlabel(student, targets_u)*mask).mean()
        # Compute the loss.
        loss_label = loss_fun(preds, labels)
        pred_class = preds.argmax(dim=1, keepdim=True)
        # print('label loss', loss_label, pred_class, labels)
        # loss = loss_label + loss_un* cfg.TRAIN.GAMMA1 + loss_mix* cfg.TRAIN.GAMMA2
        loss = loss_label + loss_un* cfg.TRAIN.GAMMA1


        # # TODO: trial version of triplet loss
        # # within one batch,
        # # check target_u (unlabeld data) and labels (labeld data), 
        # # for equal ones it's a positive match, for unequal ones it's a negative match
        # # Match shapes if possible
        # # if targets_u.size(0) != labels.size(0):
        # #     min_size = min(targets_u.size(0), labels.size(0))
        # #     targets_u = targets_u[:min_size]
        # #     labels = labels[:min_size]
        # label_check = torch.eq(targets_u, labels).to(torch.float32) 
        # labeld_features = model.forward_features(inputs)
        # unlabeld_features = model.forward_features(weak)
        # # normalize all features
        # labeld_features = F.normalize(labeld_features, p=2, dim=1)
        # unlabeld_features = F.normalize(unlabeld_features, p=2, dim=1)
        # # contrastive loss
        # contrastive_loss = compute_contrastive_loss(labeld_features, unlabeld_features, label_check, mask=mask)
        # # print("contrastive_loss", contrastive_loss)

        # triplet_loss = torch.nn.TripletMarginLoss(margin=cfg.TRAIN.TRIPLET_MARGIN, p=2, eps=1e-7)

        # # print("features", features.shape)
        # positive_features = model.forward_features(positive_buffer)
        # negative_features = model.forward_features(negative_buffer)
        # # normalize all features
        # positive_features = F.normalize(positive_features, p=2, dim=1)
        # negative_features = F.normalize(negative_features, p=2, dim=1)
        # triplet_loss = triplet_loss(labeld_features, positive_features, negative_features)

        # loss = loss + 0.5*contrastive_loss + triplet_loss
        # # loss = loss + triplet_loss

        # -----implementation of prototype triplet loss------
        labeled_features = model.forward_features(inputs)
        labeled_features = F.normalize(labeled_features, p=2, dim=1)
        unlabeled_features = model.forward_features(strong)
        unlabeled_features = F.normalize(unlabeled_features, p=2, dim=1)
        labeled_triplet_loss, unlabeled_triplet_loss, total_loss, filtered_features, filtered_pseudo_labels = proto_triplet.compute_loss_triplet_margin_with_mask(labeled_features, labels, unlabeled_features, mask, pseudo_label)
        # print("labeled_loss", labeled_triplet_loss)
        # print("unlabeled_loss", unlabeled_triplet_loss)
        # print(labeled_distance_ce_loss, unlabeled_distance_ce_loss)
        loss = loss + total_loss

        
        # ------------------------------------------------
        # check Nan Loss.
        misc.check_nan_losses(loss)

        if cur_global_batch_size >= cfg.GLOBAL_BATCH_SIZE:
            # Perform the backward pass.
            optimizer.zero_grad()
            loss.backward()
            # Update the parameters.
            optimizer.step()
        else:
            if cur_iter == 0:
                optimizer.zero_grad()
            loss.backward()
            if (cur_iter + 1) % num_iters == 0:
                for p in model.parameters():
                    p.grad /= num_iters
                optimizer.step()
                optimizer.zero_grad()

        #----update prototype-----
        # Now update prototypes **outside** compute_loss
        proto_triplet.update_prototypes(labeled_features, labels)

        if filtered_features.size(0) > 0:
            proto_triplet.update_prototypes(filtered_features, filtered_pseudo_labels)

        if model_ema:
            model_ema.update(model)

        if cfg.DETECTION.ENABLE:
            if cfg.NUM_GPUS > 1:
                loss = du.all_reduce([loss])[0]
            loss = loss.item()

            # Update and log stats.
            unlabel_meter.update_stats(None, None, None, loss, lr)
            # write to tensorboard format if available.
            if writer is not None:
                writer.add_scalars(
                    {"Train/loss": loss, "Train/lr": lr},
                    global_step=data_size * cur_epoch + cur_iter,
                )

        else:
            top1_err, top5_err = None, None
            if cfg.DATA.MULTI_LABEL:
                # Gather all the predictions across all the devices.
                if cfg.NUM_GPUS > 1:
                    [loss] = du.all_reduce([loss])
                    [loss_label] = du.all_reduce([loss_label])
                    [loss_un] = du.all_reduce(loss_un)
                loss = loss.item()
                loss_un = loss_un.item()
                loss_label = loss_label.item()
            else:
                # Compute the errors.
                num_topks_correct = metrics.topks_correct(preds, labels, (1, 5))
                top1_err, top5_err = [
                    (1.0 - x / preds.size(0)) * 100.0 for x in num_topks_correct
                ]
                # Gather all the predictions across all the devices.
                if cfg.NUM_GPUS > 1:
                    loss,loss_label, loss_un, top1_err, top5_err = du.all_reduce(
                        [loss,loss_label, loss_un, top1_err, top5_err]
                    )

                # Copy the stats from GPU to CPU (sync point).
                loss, loss_label, loss_un, labeled_triplet_loss, unlabeled_triplet_loss, top1_err, top5_err = (
                    loss.item(),
                    loss_label.item(),
                    loss_un.item(),
                    labeled_triplet_loss.item(),
                    unlabeled_triplet_loss.item(),
                    top1_err.item(),
                    top5_err.item(),
                )

            # Update and log stats.
            unlabel_meter.update_stats(
                top1_err,
                top5_err,
                loss,
                loss_label,
                loss_un,
                lr,
                inputs[0].size(0)
                * max(
                    cfg.NUM_GPUS, 1
                ),  # If running  on CPU (cfg.NUM_GPUS == 1), use 1 to represent 1 CPU.
            )
            # write to tensorboard format if available.
            if writer is not None:
                writer.add_scalars(
                    {
                        "Train/loss": loss,
                        "Train/loss_label": loss_label,
                        "Train/loss_un": loss_un,
                        "Train/lab_triplet_loss": labeled_triplet_loss,
                        "Train/unlab_triplet_loss": unlabeled_triplet_loss,
                        "Train/lr": lr,
                        "Train/Top1_err": top1_err,
                        "Train/Top5_err": top5_err,
                    },
                    global_step=data_size * cur_epoch + cur_iter,
                )

        unlabel_meter.iter_toc()  # measure allreduce for this meter
        unlabel_meter.log_iter_stats(cur_epoch, cur_iter)
        unlabel_meter.iter_tic()

    # Log epoch stats.
    unlabel_meter.log_epoch_stats(cur_epoch)
    unlabel_meter.reset()


@torch.no_grad()
def eval_epoch(val_loader, model, val_meter, cur_epoch, cfg, writer=None):
    """
    Evaluate the model on the val set.
    Args:
        val_loader (loader): data loader to provide validation data.
        model (model): model to evaluate the performance.
        val_meter (ValMeter): meter instance to record and calculate the metrics.
        cur_epoch (int): number of the current epoch of training.
        cfg (CfgNode): configs. Details can be found in
            slowfast/config/defaults.py
        writer (TensorboardWriter, optional): TensorboardWriter object
            to writer Tensorboard log.
    """

    # Evaluation mode enabled. The running stats would not be updated.
    model.eval()
    val_meter.iter_tic()
    # TODO: why inputs_fast is here??
    # for cur_iter, (inputs,inputs_fast, labels, _, meta) in enumerate(val_loader):
    for cur_iter, (inputs, labels, _, meta) in enumerate(val_loader):
        if cfg.NUM_GPUS:
            # Transferthe data to the current GPU device.
            if isinstance(inputs, (list,)):
                for i in range(len(inputs)):
                    inputs[i] = inputs[i].cuda(non_blocking=True)
                    # inputs_fast[i] = inputs_fast[i].cuda(non_blocking=True)
            else:
                inputs = inputs.cuda(non_blocking=True)
                # inputs_fast = inputs_fast.cuda(non_blocking=True)
            labels = labels.cuda()

            # TODO: why do we need meta here
            # for key, val in meta.items():
            #     if isinstance(val, (list,)):
            #         for i in range(len(val)):
            #             val[i] = val[i].cuda(non_blocking=True)
            #     else:
            #         meta[key] = val.cuda(non_blocking=True)
        val_meter.data_toc()

        if cfg.DETECTION.ENABLE:
            # Compute the predictions.
            preds = model(inputs, meta["boxes"])
            ori_boxes = meta["ori_boxes"]
            metadata = meta["metadata"]

            if cfg.NUM_GPUS:
                preds = preds.cpu()
                ori_boxes = ori_boxes.cpu()
                metadata = metadata.cpu()

            if cfg.NUM_GPUS > 1:
                preds = torch.cat(du.all_gather_unaligned(preds), dim=0)
                ori_boxes = torch.cat(du.all_gather_unaligned(ori_boxes), dim=0)
                metadata = torch.cat(du.all_gather_unaligned(metadata), dim=0)

            val_meter.iter_toc()
            # Update and log stats.
            val_meter.update_stats(preds, ori_boxes, metadata)

        else:
            preds = model(inputs)

            if cfg.DATA.MULTI_LABEL:
                if cfg.NUM_GPUS > 1:
                    preds, labels = du.all_gather([preds, labels])
            else:
                # Compute the errors.
                num_topks_correct = metrics.topks_correct(preds, labels, (1, 5))

                # Combine the errors across the GPUs.
                top1_err, top5_err = [
                    (1.0 - x / preds.size(0)) * 100.0 for x in num_topks_correct
                ]
                if cfg.NUM_GPUS > 1:
                    top1_err, top5_err = du.all_reduce([top1_err, top5_err])

                # Copy the errors from GPU to CPU (sync point).
                top1_err, top5_err = top1_err.item(), top5_err.item()

                val_meter.iter_toc()
                # Update and log stats.
                val_meter.update_stats(
                    top1_err,
                    top5_err,
                    inputs[0].size(0)
                    * max(
                        cfg.NUM_GPUS, 1
                    ),  # If running  on CPU (cfg.NUM_GPUS == 1), use 1 to represent 1 CPU.
                )
                # write to tensorboard format if available.
                if writer is not None:
                    writer.add_scalars(
                        {"Val/Top1_err": top1_err, "Val/Top5_err": top5_err},
                        global_step=len(val_loader) * cur_epoch + cur_iter,
                    )

            val_meter.update_predictions(preds, labels)

        val_meter.log_iter_stats(cur_epoch, cur_iter)
        val_meter.iter_tic()

    # Log epoch stats.
    val_meter.log_epoch_stats(cur_epoch)
    # write to tensorboard format if available.
    if writer is not None:
        if cfg.DETECTION.ENABLE:
            writer.add_scalars(
                {"Val/mAP": val_meter.full_map}, global_step=cur_epoch
            )
        else:
            all_preds = [pred.clone().detach() for pred in val_meter.all_preds]
            all_labels = [
                label.clone().detach() for label in val_meter.all_labels
            ]
            if cfg.NUM_GPUS:
                all_preds = [pred.cpu() for pred in all_preds]
                all_labels = [label.cpu() for label in all_labels]
            writer.plot_eval(
                preds=all_preds, labels=all_labels, global_step=cur_epoch
            )

    val_meter.reset()


def calculate_and_update_precise_bn(loader, model, num_iters=200, use_gpu=True):
    """
    Update the stats in bn layers by calculate the precise stats.
    Args:
        loader (loader): data loader to provide training data.
        model (model): model to update the bn stats.
        num_iters (int): number of iterations to compute and update the bn stats.
        use_gpu (bool): whether to use GPU or not.
    """

    def _gen_loader():
        for inputs, *_ in loader:
            if use_gpu:
                if isinstance(inputs, (list,)):
                    for i in range(len(inputs)):
                        inputs[i] = inputs[i].cuda(non_blocking=True)
                else:
                    inputs = inputs.cuda(non_blocking=True)
            yield inputs

    # Update the bn stats.
    update_bn_stats(model, _gen_loader(), num_iters)


def build_trainer(cfg):
    """
    Build training model and its associated tools, including optimizer,
    dataloaders and meters.
    Args:
        cfg (CfgNode): configs. Details can be found in
            slowfast/config/defaults.py
    Returns:
        model (nn.Module): training model.
        optimizer (Optimizer): optimizer.
        train_loader (DataLoader): training data loader.
        val_loader (DataLoader): validatoin data loader.
        precise_bn_loader (DataLoader): training data loader for computing
            precise BN.
        train_meter (TrainMeter): tool for measuring training stats.
        val_meter (ValMeter): tool for measuring validation stats.
    """
    # Build the video model and print model statistics.
    model = build_model(cfg)
    if du.is_master_proc() and cfg.LOG_MODEL_INFO:
        misc.log_model_info(model, cfg, use_train_input=True)

    # Construct the optimizer.
    optimizer = optim.construct_optimizer(model, cfg)

    # Create the video train and val loaders.
    train_loader = construct_dummy_loader(batch_size=cfg.TRAIN.BATCH_SIZE, num_samples=100, labeled=True)
    val_loader = construct_dummy_loader(batch_size=cfg.TEST.BATCH_SIZE, num_samples=50, labeled=True)

    precise_bn_loader = loader.construct_loader(
        cfg, "train", is_precise_bn=True
    )
    # Create meters.
    train_meter = TrainMeter(len(train_loader), cfg)
    val_meter = ValMeter(len(val_loader), cfg)

    return (
        model,
        optimizer,
        train_loader,
        val_loader,
        precise_bn_loader,
        train_meter,
        val_meter,
    )


def train(cfg):
    """
    Train a video model for many epochs on train set and evaluate it on val set.
    Args:
        cfg (CfgNode): configs. Details can be found in
            slowfast/config/defaults.py
    """
    # Set up environment.
    du.init_distributed_training(cfg)
    # Set random seed from configs.
    np.random.seed(cfg.RNG_SEED)
    torch.manual_seed(cfg.RNG_SEED)
    random.seed(cfg.RNG_SEED)

    # Setup logging format.
    logging.setup_logging(cfg.OUTPUT_DIR)

    # Init multigrid.
    multigrid = None
    if cfg.MULTIGRID.LONG_CYCLE or cfg.MULTIGRID.SHORT_CYCLE:
        multigrid = MultigridSchedule()
        cfg = multigrid.init_multigrid(cfg)
        if cfg.MULTIGRID.LONG_CYCLE:
            cfg, _ = multigrid.update_long_cycle(cfg, cur_epoch=0)
    # Print config.
    logger.info("Train with config:")
    logger.info(pprint.pformat(cfg))

    save_config(cfg, cfg.OUTPUT_DIR)

    # Build the video model and print model statistics.
    model = build_model(cfg)
    if cfg.SOLVER.FP16:
        model = model.to(dtype=torch.float16)

    if du.is_master_proc() and cfg.LOG_MODEL_INFO:
        misc.log_model_info(model, cfg, use_train_input=True)

    # Construct the optimizer.
    optimizer = optim.construct_optimizer(model, cfg)

    # TODO: check functionality
    # Load a checkpoint to resume training if applicable.
    if cfg.TRAIN.AUTO_RESUME and cu.has_checkpoint(cfg.OUTPUT_DIR):
        last_checkpoint = cu.get_last_checkpoint(cfg.OUTPUT_DIR)
        assert cu.has_checkpoint(cfg.OUTPUT_DIR), "No checkpoint found in {}.".format(
            cfg.OUTPUT_DIR
        )
        logger.info("Load from last checkpoint: {}".format(last_checkpoint))
        cu.load_checkpoint(
            last_checkpoint,
            model,
            optimizer
        )
        # Get the last epoch.
        start_epoch = cu.load_train_checkpoint(cfg, model, optimizer)
    else:
        start_epoch = 0
        # cu.load_checkpoint(cfg.TRAIN.CHECKPOINT_FILE_PATH, model)
    if cfg.TRAIN.ONLY_SEMI:
        start_epoch = cfg.TRAIN.WARM_EPOCH
        cu.load_checkpoint(cfg.TRAIN.CHECKPOINT_FILE_PATH, model)


    # Create the video train and val loaders.
    # train_loader = construct_dummy_loader(batch_size=cfg.TRAIN.BATCH_SIZE, num_samples=100, labeled=True)
    train_loader = DataLoader(Cholec80_train_dataset, batch_size=cfg.TRAIN.BATCH_SIZE, shuffle=True, num_workers=16, drop_last=True)
    train_loader_basic = DataLoader(Cholec80_train_dataset_basic, batch_size=cfg.TEST.BATCH_SIZE, shuffle=True, num_workers=16, drop_last=True)
    # val_loader = construct_dummy_loader(batch_size=cfg.TEST.BATCH_SIZE, num_samples=20, labeled=True)
    val_loader = DataLoader(Cholec80_val_dataset, batch_size=cfg.TEST.BATCH_SIZE, shuffle=False, num_workers=16)
    # unlabel_loader = construct_dummy_loader(batch_size=cfg.TRAIN.BATCH_SIZE, num_samples=20, labeled=False)
    unlabel_loader = DataLoader(Cholec80_unlabelled_dataset, batch_size=cfg.TRAIN.BATCH_SIZE, shuffle=True, num_workers=16, drop_last=True)

    # precise_bn_loader = (
    #     loader.construct_loader(cfg, "train", is_precise_bn=True)
    #     if cfg.BN.USE_PRECISE_STATS
    #     else None
    # )
    # precise_bn_loader = construct_dummy_loader(batch_size=cfg.TRAIN.BATCH_SIZE, num_samples=20, labeled=True)

    train_meter = TrainMeter(len(train_loader), cfg)
    unlabel_meter = UnlabelMeter(len(unlabel_loader), cfg)
    val_meter = ValMeter(len(val_loader), cfg)

    # set up writer for logging to Tensorboard format.
    if cfg.TENSORBOARD.ENABLE and du.is_master_proc(
        cfg.NUM_GPUS * cfg.NUM_SHARDS
    ):
        writer = tb.TensorboardWriter(cfg)
    else:
        writer = None

    # Perform the training loop.
    logger.info("Start epoch: {}".format(start_epoch + 1))

    #labeled training
    for cur_epoch in range(start_epoch, cfg.TRAIN.WARM_EPOCH):
        if cfg.MULTIGRID.LONG_CYCLE:
            cfg, changed = multigrid.update_long_cycle(cfg, cur_epoch)
            if changed:
                (
                    model,
                    optimizer,
                    train_loader,
                    val_loader,
                    precise_bn_loader,
                    train_meter,
                    val_meter,
                ) = build_trainer(cfg)

                # Load checkpoint.
                if cu.has_checkpoint(cfg.OUTPUT_DIR):
                    last_checkpoint = cu.get_last_checkpoint(cfg.OUTPUT_DIR)
                    assert "{:05d}.pyth".format(cur_epoch) in last_checkpoint
                else:
                    last_checkpoint = cfg.TRAIN.CHECKPOINT_FILE_PATH
                logger.info("Load from {}".format(last_checkpoint))
                cu.load_checkpoint(
                    last_checkpoint, model, cfg.NUM_GPUS > 1, optimizer
                )

        # Shuffle the dataset.
        loader.shuffle_dataset(train_loader, cur_epoch)

        # Train for one epoch.
        train_epoch(
            train_loader, model, optimizer, train_meter, cur_epoch, cfg, writer
        )

        is_eval_epoch = (cur_epoch % cfg.TRAIN.EVAL_PERIOD == 0)
        is_checkp_epoch = (cur_epoch % cfg.TRAIN.CHECKPOINT_PERIOD == 0)

        # if (cur_epoch+1) % 5 == 0:
        #     is_checkp_epoch = True
        #     is_eval_epoch = True
        # else:
        #     is_checkp_epoch = False
        #     is_eval_epoch = False

        # Compute precise BN stats.
        if (
            (is_checkp_epoch or is_eval_epoch)
            and cfg.BN.USE_PRECISE_STATS
            and len(get_bn_modules(model)) > 0
        ):
            calculate_and_update_precise_bn(
                precise_bn_loader,
                model,
                min(cfg.BN.NUM_BATCHES_PRECISE, len(precise_bn_loader)),
                cfg.NUM_GPUS > 0,
            )
        _ = misc.aggregate_sub_bn_stats(model)

        # Save a checkpoint.
        if is_checkp_epoch:
            cu.save_checkpoint(cfg.OUTPUT_DIR, model, optimizer, cur_epoch, cfg)
        # Evaluate the model on validation set.
        if is_eval_epoch:
            eval_epoch(val_loader, model, val_meter, cur_epoch, cfg, writer)


    #set ema_model
    model_ema = ModelEmaV2(model,decay=cfg.TRAIN.EMA)
    # model_ema = None
    #unlabeled training
    for cur_epoch in range(cfg.TRAIN.WARM_EPOCH, cfg.SOLVER.MAX_EPOCH):
        if cfg.MULTIGRID.LONG_CYCLE:
            cfg, changed = multigrid.update_long_cycle(cfg, cur_epoch)
            if changed:
                (
                    model,
                    optimizer,
                    train_loader,
                    val_loader,
                    precise_bn_loader,
                    train_meter,
                    val_meter,
                ) = build_trainer(cfg)

                # Load checkpoint.
                if cu.has_checkpoint(cfg.OUTPUT_DIR):
                    last_checkpoint = cu.get_last_checkpoint(cfg.OUTPUT_DIR)
                    assert "{:05d}.pyth".format(cur_epoch) in last_checkpoint
                else:
                    last_checkpoint = cfg.TRAIN.CHECKPOINT_FILE_PATH
                logger.info("Load from {}".format(last_checkpoint))
                cu.load_checkpoint(
                    last_checkpoint, model, cfg.NUM_GPUS > 1, optimizer
                )

        # Shuffle the dataset.
        loader.shuffle_dataset(train_loader, cur_epoch)
        loader.shuffle_dataset(unlabel_loader, cur_epoch)


        FEATURE_DIM = 768
        proto_triplet = PrototypeTripletLoss(cfg, FEATURE_DIM)
        proto_triplet = proto_triplet.init_prototypes(model, train_loader_basic, device='cuda')

        # Train for one epoch.
        ssl_train_epoch(
            train_loader, unlabel_loader, model,model_ema, optimizer, unlabel_meter, cur_epoch, cfg, writer, proto_triplet
        )
        is_eval_epoch = (cur_epoch % cfg.TRAIN.EVAL_PERIOD == 0)
        is_checkp_epoch = (cur_epoch % cfg.TRAIN.CHECKPOINT_PERIOD == 0)
        # if (cur_epoch+1) % 5 == 0:
        #     is_checkp_epoch = True
        #     is_eval_epoch = True
        # else:
        #     is_checkp_epoch = False
        #     is_eval_epoch = False

        # Compute precise BN stats.
        if (
            (is_checkp_epoch or is_eval_epoch)
            and cfg.BN.USE_PRECISE_STATS
            and len(get_bn_modules(model)) > 0
        ):
            calculate_and_update_precise_bn(
                precise_bn_loader,
                model,
                min(cfg.BN.NUM_BATCHES_PRECISE, len(precise_bn_loader)),
                cfg.NUM_GPUS > 0,
            )
        _ = misc.aggregate_sub_bn_stats(model)

        # Save a checkpoint.
        if is_checkp_epoch:
            if model_ema is None:
                cu.save_checkpoint(cfg.OUTPUT_DIR, model, optimizer, cur_epoch, cfg)
            else:
                cu.save_checkpoint(cfg.OUTPUT_DIR, model, optimizer, cur_epoch, cfg, custom_name='student')
                cu.save_checkpoint(cfg.OUTPUT_DIR, model_ema.module, optimizer, cur_epoch, cfg, custom_name='teacher')

        # Evaluate the model on validation set.
        if is_eval_epoch:
            if model_ema is None:
                eval_epoch(val_loader, model, val_meter, cur_epoch, cfg, writer)
            else:
                eval_epoch(val_loader, model, val_meter, cur_epoch, cfg, writer)
                eval_epoch(val_loader, model_ema.module, val_meter, cur_epoch, cfg, writer)

    if writer is not None:
        writer.close()

def save_config(cfg, output_dir):
    """
    Save the configuration to a file.
    
    Args:
        cfg: The configuration object loaded from the file.
        save_path (str): The path where the configuration file will be saved.
    """
    # Ensure the save directory exists
    save_path = os.path.join(output_dir, "config.yaml")
    
    # Convert cfg to a dictionary (if it's a custom object)
    if hasattr(cfg, "dump"):
        cfg_dict = yaml.safe_load(cfg.dump())
    elif isinstance(cfg, dict):
        cfg_dict = cfg
    else:
        raise ValueError("Unsupported configuration format. Provide a serializable cfg object.")
    
    # Save as YAML
    with open(save_path, "w") as f:
        yaml.dump(cfg_dict, f, default_flow_style=False)

def save_script(script_path, output_dir):
    """
    Save a copy of the training script to the output directory.
    
    Args:
        script_path (str): Path to the script being executed (e.g., "training.py").
        output_dir (str): Directory where the script copy will be saved.
    """
    try:
        # Ensure the output directory exists
        os.makedirs(output_dir, exist_ok=True)
        
        # Define the destination path for the script
        dest_path = os.path.join(output_dir, os.path.basename(script_path))
        
        # Copy the script to the output directory
        shutil.copyfile(script_path, dest_path)
        print(f"Script {script_path} saved to {dest_path}")
    except Exception as e:
        print(f"Failed to save script: {e}")
        
if __name__ == "__main__":
    from timesformer.utils.parser import load_config, parse_args
    args = parse_args()
    cfg = load_config(args)
    # make a dummy input and load model
    model = build_model(cfg)
    model.dtype = torch.float16
    # print(model)

    # dummy_input = torch.randn(1, 3, 96, 224, 224)
    # model = model.cuda()
    # model.train()
    # dummy_input = dummy_input.cuda()
    # # forward pass
    # output = model.forward(dummy_input)
    # print(output.shape)
    num_frames = cfg.DATA.NUM_FRAMES
    input_size = 224
    patch_size = (16, 16)
    window_size = (num_frames, input_size // patch_size[0], input_size // patch_size[1])


    opts = Namespace()
    opts.data_path = "/projects/0/prjs0797/Cholec80"
    opts.data_set = "Cholec80"
    opts.data_strategy = "online"
    opts.output_mode = "key_frame"
    # TODO: check the implementation of get_args
    opts.reprob = 0.25
    # opts.aa= "rand-m7-n4-mstd0.5-inc1"
    opts.aa = "rand-m9-n5-mstd0.8-inc1"
    opts.train_interpolation = "bicubic"
    opts.remode = "pixel"
    opts.recount = 1
    opts.data_type = 'fp16'if cfg.SOLVER.FP16 else 'fp32'
    print(opts)

    Cholec80_train_dataset_basic = PhaseDataset_Cholec80(
        anno_path=os.path.join(opts.data_path, "labels_pkl", "train", cfg.TRAIN.DATASET),
        data_path=opts.data_path,
        mode="train",
        data_strategy="online",
        output_mode="key_frame",
        cut_black=False,
        clip_len=cfg.DATA.NUM_FRAMES,
        frame_sample_rate=2,
        crop_size=224,
        short_side_size=224,
        new_height=224,
        new_width=224,
        keep_aspect_ratio=True,
        args=opts,
    )

    # make a subset of the dataset of random samples
    random_indices = np.random.choice(len(Cholec80_train_dataset_basic), 8888, replace=False)
    Cholec80_train_dataset_basic = torch.utils.data.Subset(Cholec80_train_dataset_basic, random_indices)

    Cholec80_train_dataset = PhaseDataset_Cholec80_triplet(
        anno_path=os.path.join(opts.data_path, "labels_pkl", "train", cfg.TRAIN.DATASET),
        data_path=opts.data_path,
        mode="train",
        data_strategy="online",
        output_mode="key_frame",
        cut_black=False,
        clip_len=cfg.DATA.NUM_FRAMES,
        frame_sample_rate=2,
        crop_size=224,
        short_side_size=224,
        new_height=224,
        new_width=224,
        keep_aspect_ratio=True,
        args=opts,
    )

    Cholec80_val_dataset = PhaseDataset_Cholec80(
        anno_path=os.path.join(opts.data_path, "labels_pkl", "val", "1fpsval.pickle"),
        data_path=opts.data_path,
        mode="val",
        data_strategy="online",
        output_mode="key_frame",
        cut_black=False,
        clip_len=cfg.DATA.NUM_FRAMES,
        frame_sample_rate=2,
        crop_size=224,
        short_side_size=224,
        new_height=224,
        new_width=224,
        keep_aspect_ratio=True,
        args=opts,
    )

    Cholec80_unlabelled_dataset = PhaseDataset_Cholec80_unlabelled(
        anno_path=os.path.join(opts.data_path, "labels_pkl", "unlabelled", "1-12-1fpsunlabelled.pickle"),
        data_path=opts.data_path,
        mode="unlabelled",
        data_strategy="online",
        output_mode="key_frame",
        cut_black=False,
        clip_len=cfg.DATA.NUM_FRAMES,
        weak_sample_rate=2,  # 0表示指数级间隔，-1表示随机间隔设置, -2表示递增间隔, used for weak augmentation
        strong_sample_rate=-2,  # 0表示指数级间隔，-1表示随机间隔设置, -2表示递增间隔, used for strong augmentation
        frame_sample_rate=None,
        crop_size=224,
        short_side_size=224,
        new_height=224,
        new_width=224,
        keep_aspect_ratio=True,
        args=opts,
    )


    print("Train dataset length:", len(Cholec80_train_dataset))
    print("Val dataset length:", len(Cholec80_val_dataset))
    print("Unlabelled dataset length:", len(Cholec80_unlabelled_dataset))
    # make all datasets shorter for debugging
    # Cholec80_train_dataset = torch.utils.data.Subset(Cholec80_train_dataset, range(60))
    # Cholec80_val_dataset = torch.utils.data.Subset(Cholec80_val_dataset, range(20))
    # Cholec80_unlabelled_dataset = torch.utils.data.Subset(Cholec80_unlabelled_dataset, range(40))

    save_script(__file__, cfg.OUTPUT_DIR)
    train(cfg)