# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

"""Multi-view test a video classification model."""

import numpy as np
import os
import pickle
import torch
from fvcore.common.file_io import PathManager
import cv2
from einops import rearrange, reduce, repeat
import scipy.io

import timesformer.utils.checkpoint as cu
import timesformer.utils.distributed as du
import timesformer.utils.logging as logging
import timesformer.utils.misc as misc
import timesformer.visualization.tensorboard_vis as tb
from timesformer.datasets import loader
from timesformer.models import build_model
from timesformer.utils.meters import TestMeter

import yaml
from torch.utils.data import Subset
import random
import csv

logger = logging.get_logger(__name__)

from torch.utils.data import Dataset, DataLoader
from argparse import Namespace
from timesformer.phase_datasets.phase.Cholec80_phase import PhaseDataset_Cholec80
from timesformer.phase_datasets.phase.Cholec80_phase_unlabelled import PhaseDataset_Cholec80_unlabelled

from collections import deque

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
            return video, video, label.item(), idx, {}
        else:
            label = torch.tensor(-1)
            # For unlabeled data, only return the video tensor
            return video, video, label, idx, {}

# Function to construct dummy DataLoader
def construct_dummy_loader(batch_size=4, num_samples=10, labeled=True):
    dataset = DummyVideoDataset(num_samples=num_samples, labeled=labeled)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    return dataloader

def temporal_smoothing(predictions, window_size=5, confidence_threshold=0.5):
    """
    Perform temporal smoothing on the predictions to prevent sudden changes.
    
    Args:
        predictions (list of tuples): A list where each element is a tuple (confidence, class_id).
        window_size (int): The size of the temporal window to smooth over.
        confidence_threshold (float): Minimum confidence required to consider a prediction stable.
        
    Returns:
        list of int: Smoothed predictions (class IDs).
    """
    smoothed_predictions = []
    window = deque(maxlen=window_size)
    
    for confidence, class_id in predictions:
        # Add the current prediction to the window
        window.append((confidence, class_id))
        
        # Compute the average confidence for each class in the window
        class_confidence = {}
        for conf, cls in window:
            if cls not in class_confidence:
                class_confidence[cls] = []
            class_confidence[cls].append(conf)
        
        # Calculate the smoothed class based on the maximum average confidence
        max_avg_confidence = 0
        smoothed_class = None
        for cls, confs in class_confidence.items():
            avg_conf = np.mean(confs)
            if avg_conf > max_avg_confidence and avg_conf > confidence_threshold:
                max_avg_confidence = avg_conf
                smoothed_class = cls
        
        # If no class meets the confidence threshold, use the last class in the window
        if smoothed_class is None:
            smoothed_class = window[-1][1]
        
        smoothed_predictions.append(smoothed_class)
    
    return smoothed_predictions


# make a subset of 50 samples
# Cholec80_test_dataset = torch.utils.data.Subset(Cholec80_test_dataset, range(50))

@torch.no_grad()
def perform_test(test_loader, model, test_meter, cfg, writer=None):
    """
    For classification:
    Perform mutli-view testing that uniformly samples N clips from a video along
    its temporal axis. For each clip, it takes 3 crops to cover the spatial
    dimension, followed by averaging the softmax scores across all Nx3 views to
    form a video-level prediction. All video predictions are compared to
    ground-truth labels and the final testing performance is logged.
    For detection:
    Perform fully-convolutional testing on the full frames without crop.
    Args:
        test_loader (loader): video testing loader.
        model (model): the pretrained video model to test.
        test_meter (TestMeter): testing meters to log and ensemble the testing
            results.
        cfg (CfgNode): configs. Details can be found in
            slowfast/config/defaults.py
        writer (TensorboardWriter object, optional): TensorboardWriter object
            to writer Tensorboard log.
    """
    # Enable eval mode.
    model.eval()
    test_meter.iter_tic()
    if cfg.TEST.SAVE_RESULTS_PATH != "":
        save_path = os.path.join(cfg.OUTPUT_DIR, cfg.TEST.SAVE_RESULTS_PATH)
        save_path = os.path.join(save_path, "debug_predictions")
        # Ensure save_path is treated as a directory
        os.makedirs(save_path, exist_ok=True)  # Create the directory if it doesn't exist
        # make a prediction.yaml file in the save_path
        predictions_path = os.path.join(save_path, "predictions_train_val_test.yaml")
        features_path = os.path.join(save_path, 'features_train_val_test/')
        csv_path = os.path.join(save_path, 'predictions.csv')
        os.makedirs(features_path, exist_ok=True)
    # Create a dictionary to store predictions for each video
    predictions_dict = {}

    # features should have dimension T *768
    previous_video_id_str = None  # Track the previous video_id_str
    features_list = []
    smoothed_predictions = []
    
    for cur_iter, (inputs, labels, video_idx, meta) in enumerate(test_loader):
        if cfg.NUM_GPUS:
            # Transfer the data to the current GPU device.
            if isinstance(inputs, (list,)):
                for i in range(len(inputs)):
                    inputs[i] = inputs[i].cuda(non_blocking=True)
                    # inputs_fast[i] = inputs_fast[i].cuda(non_blocking=True)
            else:
                inputs = inputs.cuda(non_blocking=True)
                # inputs_fast = inputs_fast.cuda(non_blocking=True)

            # Transfer the data to the current GPU device.
            labels = labels.cuda()
        test_meter.data_toc()

        # Perform the forward pass.
        preds = model(inputs)
        features = model.forward_features(inputs)
        features = features.cpu().numpy()


        if cfg.NUM_GPUS:
            preds = preds.cpu()
            labels = labels.cpu()
            assert len(video_idx) == 1
            video_idx = video_idx[0]
            unique_id, video_id_str, frame_id = video_idx.strip().split('_')
            string = "{} {} {} {} {} {}\n".format(
                            unique_id,
                            video_id_str,
                            frame_id,
                            preds,
                            torch.argmax(preds).item(),
                            labels
                        )
            with open(csv_path, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    unique_id,
                    video_id_str,
                    frame_id,
                    preds.tolist(),  # convert tensor to list for readability
                    torch.argmax(preds).item(),
                    labels.tolist()  # convert tensor to list
                ])
            # print(string)
            video_id_str_short = video_id_str.split('video')[1]
            


            # Check if this video_id_str_short is already in predictions_dict
            if video_id_str not in predictions_dict:
                # Initialize the dictionary for this video
                predictions_dict[video_id_str] = {
                    "predictions": [],
                    "fps": 1  # Add the fps entry
                }
                # Write initial entry to predictions.yaml
                with open(predictions_path, "a") as f_pred:
                    f_pred.write(f"'{video_id_str_short}':\n")
            
            if previous_video_id_str and video_id_str != previous_video_id_str:
                # Save features and reset the features list
                if features_list:
                    video_features_path = os.path.join(features_path, f"{previous_video_id_str}.npy")
                    np.save(video_features_path, np.concatenate(features_list, axis=0))
                    features_list = []

            # Append the current prediction to the 'predictions' list
            # predictions_dict[video_id_str_short]["predictions"].append(torch.argmax(preds).item())
            confidence, predicted_class = torch.softmax(preds, dim=1).max(dim=1)
            print(confidence.item(), predicted_class.item())
            predictions_dict[video_id_str]["predictions"].append((confidence.item(), predicted_class.item()))
            # Write the current prediction to predictions.yaml
            with open(predictions_path, "a") as f_pred:
                f_pred.write(f"- {torch.argmax(preds).item()}\n")

            features_list.append(features)
            
            if cur_iter == len(test_loader) - 1:
                # save the last video features
                video_features_path = os.path.join(features_path, f"{video_id_str}.npy")
                np.save(video_features_path, np.concatenate(features_list, axis=0))
                features_list = []

            
            previous_video_id_str = video_id_str
            
                
                
            test_meter.iter_toc()
            # Update and log stats.
            # TODO: no multi-view supported in phase dataset, clip_idx is always 1
            test_meter.update_stats(
                preds.detach(), labels.detach(), str(video_idx), clip_ids=['1']
            )
            test_meter.log_iter_stats(cur_iter)

        test_meter.iter_tic()

    # Log epoch stats and print the final testing results.
    if not cfg.DETECTION.ENABLE:
        # all preds are predictions for all videos in the test set
        all_preds = test_meter.video_preds.clone().detach()
        all_labels = test_meter.video_labels
        all_video_idx = test_meter.video_idx
        print(all_preds.shape, all_labels.shape)
        # print(all_video_idx)
        # unique_id, video_id, frame_id = video_idx.strip().split('_')
        # predictions.yaml should have the format: 'video_id': prediction for all frames in that video
        if cfg.NUM_GPUS:
            all_preds = all_preds.cpu()
            all_labels = all_labels.cpu()
        # if writer is not None:
        #     writer.plot_eval(preds=all_preds, labels=all_labels)

        if cfg.TEST.SAVE_RESULTS_PATH != "":
            save_path = os.path.join(cfg.OUTPUT_DIR, cfg.TEST.SAVE_RESULTS_PATH)

            # Ensure save_path is treated as a directory
            os.makedirs(save_path, exist_ok=True)  # Create the directory if it doesn't exist

            # Define separate file paths for predictions and ground truth
            ground_truth_path = os.path.join(save_path, "ground_truth.yaml")

            # Print shapes for debugging
            print(f"Predictions shape: {all_preds.shape}")
            print(f"Labels shape: {all_labels.shape}")

            # Apply softmax to get probabilities from raw model outputs
            logits = torch.nn.functional.softmax(all_preds, dim=1)
            print(f"Logits shape (after softmax): {logits.shape}")

            # Get the top-1 predictions (optional, based on your use case)
            _, preds = torch.max(logits, dim=1)
            print(f"Predictions shape (after argmax): {preds.shape}")

            # Create a dictionary to store predictions for each video
            video_predictions = {}

            # Loop through all video_idx and assign predictions to each video
            for idx, video_id in enumerate(all_video_idx):
                print(f"Processing idx {idx} with video_id {video_id}")

                # Extract video_id from the video_idx string (e.g., "unique_id_video_id_frame_id")
                # Assuming format: "P0011_video4_01"
                unique_id, video_id_str, frame_id = video_id.strip().split('_')

                # Extract video_id_str_short by splitting and processing video_id_str
                video_id_str_short = video_id_str.split('video')[1]

                # If the video_id_str_short is not in the dictionary, add it
                if video_id_str_short not in video_predictions:
                    video_predictions[video_id_str_short] = []

                # Append the prediction for this frame to the video_predictions dictionary
                video_predictions[video_id_str_short].append(preds[idx].item())  # Store prediction for this frame


            # Save ground truth to YAML
            # with open(ground_truth_path, "w") as f_label:
            #     yaml.dump(
            #         {"ground_truth": all_labels.tolist()},  # Convert tensors to lists
            #         f_label,
            #         default_flow_style=False  # Makes YAML output human-readable
            #     )
            #     print(f"Ground truth saved to {ground_truth_path}")

            logger.info(
                "Successfully saved prediction results to {}".format(save_path)
            )

    debug_file_path = os.path.join(save_path, "predictions_debug2.yaml")
    with open(debug_file_path, "w") as debug_file:
        yaml.dump(predictions_dict, debug_file, default_flow_style=False)
    print(f"Predictions dictionary saved to {debug_file_path}")
 

    test_meter.finalize_metrics()
    return test_meter


def test(cfg):
    """
    Perform multi-view testing on the pretrained video model.
    Args:
        cfg (CfgNode): configs. Details can be found in
            slowfast/config/defaults.py
    """
    # Set up environment.
    du.init_distributed_training(cfg)
    # Set random seed from configs.
    np.random.seed(cfg.RNG_SEED)
    torch.manual_seed(cfg.RNG_SEED)

    # Setup logging format.
    logging.setup_logging(cfg.OUTPUT_DIR)

    # Print config.
    logger.info("Test with config:")
    logger.info(cfg)

    # Build the video model and print model statistics.
    model = build_model(cfg)
    if cfg.SOLVER.FP16:
        model = model.to(dtype=torch.float16)
    if du.is_master_proc() and cfg.LOG_MODEL_INFO:
        misc.log_model_info(model, cfg, use_train_input=False)

    cu.load_test_checkpoint(cfg, model)

    # Create video testing loaders.
    # test_loader = loader.construct_loader(cfg, "test")
    # test_loader = construct_dummy_loader(batch_size=cfg.TEST.BATCH_SIZE, num_samples=30, labeled=True)

    # combine datasets to test
    combined_dataset = Cholec80_train_dataset + Cholec80_val_dataset + Cholec80_test_dataset

    test_loader = DataLoader(combined_dataset, batch_size=cfg.TEST.BATCH_SIZE, shuffle=False, num_workers=16)
    logger.info("Testing model for {} iterations".format(len(test_loader)))

    assert (
        len(test_loader.dataset)
        % (cfg.TEST.NUM_ENSEMBLE_VIEWS * cfg.TEST.NUM_SPATIAL_CROPS)
        == 0
    )
    # Create meters for multi-view testing.
    test_meter = TestMeter(
        len(test_loader.dataset)
        // (cfg.TEST.NUM_ENSEMBLE_VIEWS * cfg.TEST.NUM_SPATIAL_CROPS),
        cfg.TEST.NUM_ENSEMBLE_VIEWS * cfg.TEST.NUM_SPATIAL_CROPS,
        cfg.MODEL.NUM_CLASSES,
        len(test_loader),
        cfg.DATA.MULTI_LABEL,
        cfg.DATA.ENSEMBLE_METHOD,
    )

    # Set up writer for logging to Tensorboard format.
    if cfg.TENSORBOARD.ENABLE and du.is_master_proc(
        cfg.NUM_GPUS * cfg.NUM_SHARDS
    ):
        writer = tb.TensorboardWriter(cfg)
    else:
        writer = None

    # # Perform multi-view test on the entire dataset.
    test_meter = perform_test(test_loader, model, test_meter, cfg, writer)
    if writer is not None:
        writer.close()

if __name__ == "__main__":
    from timesformer.utils.parser import load_config, parse_args
    args = parse_args()
    cfg = load_config(args)
    

    

    opts = Namespace()
    opts.data_path = "/projects/0/prjs0797/Cholec80"
    opts.data_set = "Cholec80"
    opts.data_strategy = "online"
    opts.output_mode = "key_frame"
    opts.sampling_rate = 4
    opts.reprob = 0.25
    opts.aa= "rand-m7-n4-mstd0.5-inc1"
    opts.train_interpolation = "bicubic"
    opts.remode = "pixel"
    opts.recount = 1
    opts.data_type = 'fp16'
    print(opts)

    Cholec80_train_dataset = PhaseDataset_Cholec80(
        anno_path=os.path.join(opts.data_path, "labels_pkl", "train", cfg.TRAIN.DATASET),
        data_path=opts.data_path,
        mode="test",
        data_strategy="online",
        output_mode="key_frame",
        cut_black=False,
        clip_len=cfg.DATA.NUM_FRAMES,
        frame_sample_rate=1,
        crop_size=224,
        short_side_size=224,
        new_height=224,
        new_width=224,
        keep_aspect_ratio=True,
        args=opts,
    )
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    Cholec80_val_dataset = PhaseDataset_Cholec80(
        anno_path=os.path.join(opts.data_path, "labels_pkl", "val", "1fpsval.pickle"),
        data_path=opts.data_path,
        mode="test",
        data_strategy="online",
        output_mode="key_frame",
        cut_black=False,
        clip_len=cfg.DATA.NUM_FRAMES,
        frame_sample_rate=1,
        crop_size=224,
        short_side_size=224,
        new_height=224,
        new_width=224,
        keep_aspect_ratio=True,
        args=opts,
    )

    Cholec80_test_dataset = PhaseDataset_Cholec80(
        anno_path=os.path.join(opts.data_path, "labels_pkl", "test", "1fpstest.pickle"),
        data_path=opts.data_path,
        mode="test",
        data_strategy="online",
        output_mode="key_frame",
        cut_black=False,
        clip_len=cfg.DATA.NUM_FRAMES,
        frame_sample_rate=1,
        crop_size=224,
        short_side_size=224,
        new_height=224,
        new_width=224,
        keep_aspect_ratio=True,
        args=opts,
    )


    # Define the subset size (e.g., 100 samples)
    # subset_size = 100

    # Generate indices for the subset, make sure every video has at least one frame
    # indices = []
    # for i in range(len(Cholec80_test_dataset)):
    #     indices.append(i)
    # random.shuffle(indices)
    # indices = indices[:subset_size]

    # # Create a subset of the dataset
    # Cholec80_test_dataset = Subset(Cholec80_test_dataset, indices)


    test(cfg)