import sys
sys.path.append("/projects/0/prjs0797/Yiping/SemiVT-Surge/timesformer")
print(sys.path)

import os
import cv2
import numpy as np
from numpy.lib.function_base import disp
import torch
# import decord
import pickle
from PIL import Image
from torchvision import transforms
from phase_datasets.transforms.random_erasing import RandomErasing
import warnings
from torch.utils.data import Dataset
import random
import phase_datasets.transforms.video_transforms as video_transforms
import phase_datasets.transforms.volume_transforms as volume_transforms
from datasets import video_transform
import matplotlib.pyplot as plt
from torchvision import transforms as v2

# from phase_datasets.args_utils import get_args

import zipfile
from io import BytesIO

def spatial_sampling(
    frames,
    spatial_idx=-1,
    min_scale=256,
    max_scale=320,
    crop_size=224,
    random_horizontal_flip=True,
    inverse_uniform_sampling=False,
    aspect_ratio=None,
    scale=None,
    motion_shift=False,
):
    """
    Perform spatial sampling on the given video frames. If spatial_idx is
    -1, perform random scale, random crop, and random flip on the given
    frames. If spatial_idx is 0, 1, or 2, perform spatial uniform sampling
    with the given spatial_idx.
    Args:
        frames (tensor): frames of images sampled from the video. The
            dimension is `num frames` x `height` x `width` x `channel`.
        spatial_idx (int): if -1, perform random spatial sampling. If 0, 1,
            or 2, perform left, center, right crop if width is larger than
            height, and perform top, center, buttom crop if height is larger
            than width.
        min_scale (int): the minimal size of scaling.
        max_scale (int): the maximal size of scaling.
        crop_size (int): the size of height and width used to crop the
            frames.
        inverse_uniform_sampling (bool): if True, sample uniformly in
            [1 / max_scale, 1 / min_scale] and take a reciprocal to get the
            scale. If False, take a uniform sample from [min_scale,
            max_scale].
        aspect_ratio (list): Aspect ratio range for resizing.
        scale (list): Scale range for resizing.
        motion_shift (bool): Whether to apply motion shift for resizing.
    Returns:
        frames (tensor): spatially sampled frames.
    """
    assert spatial_idx in [-1, 0, 1, 2]
    if spatial_idx == -1:
        if aspect_ratio is None and scale is None:
            frames, _ = video_transforms.random_short_side_scale_jitter(
                images=frames,
                min_size=min_scale,
                max_size=max_scale,
                inverse_uniform_sampling=inverse_uniform_sampling,
            )
            frames, _ = video_transforms.random_crop(frames, crop_size)
        else:
            transform_func = (
                video_transforms.random_resized_crop_with_shift
                if motion_shift
                else video_transforms.random_resized_crop
            )
            frames = transform_func(
                images=frames,
                target_height=crop_size,
                target_width=crop_size,
                scale=scale,
                ratio=aspect_ratio,
            )
        if random_horizontal_flip:
            frames, _ = video_transforms.horizontal_flip(0.5, frames)
    else:
        # The testing is deterministic and no jitter should be performed.
        # min_scale, max_scale, and crop_size are expect to be the same.
        assert len({min_scale, max_scale, crop_size}) == 1
        frames, _ = video_transforms.random_short_side_scale_jitter(
            frames, min_scale, max_scale
        )
        frames, _ = video_transforms.uniform_crop(frames, crop_size, spatial_idx)
    return frames


def tensor_normalize(tensor, mean, std):
    """
    Normalize a given tensor by subtracting the mean and dividing the std.
    Args:
        tensor (tensor): tensor to normalize.
        mean (tensor or list): mean value to subtract.
        std (tensor or list): std to divide.
    """
    if tensor.dtype == torch.uint8:
        tensor = tensor.float()
        tensor = tensor / 255.0
    if type(mean) == list:
        mean = torch.tensor(mean)
    if type(std) == list:
        std = torch.tensor(std)
    tensor = tensor - mean
    tensor = tensor / std
    return tensor

def load_image_from_zip(zip_path, image_path):
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        try:
            with zip_ref.open(image_path) as file:
                # Read the image data into a buffer
                img_data = file.read()
                
                # Convert the buffer to a numpy array
                img_array = np.frombuffer(img_data, np.uint8)
                
                # Decode the image using OpenCV
                img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                return img
        except KeyError:
            raise RuntimeError(f"Image {image_path} not found in zip file {zip_path}")

class PhaseDataset_Cholec80_unlabelled(Dataset):
    """Load video phase recognition dataset."""

    def __init__(
        self,
        anno_path="data/Cholec80/labels_pkl/train/1fpsunlabelled.pickle",
        data_path="data/Cholec80",
        mode="unlabelled",  # only unlabelled
        data_strategy="online",  # offline
        output_mode="key_frame",  # all_frame
        cut_black=False,
        clip_len=16,
        weak_sample_rate=2,  # 0表示指数级间隔，-1表示随机间隔设置, -2表示递增间隔, used for weak augmentation
        strong_sample_rate=4,  # 0表示指数级间隔，-1表示随机间隔设置, -2表示递增间隔, used for strong augmentation
        frame_sample_rate=None,
        crop_size=224,
        short_side_size=256,
        new_height=256,
        new_width=340,
        keep_aspect_ratio=True,
        args=None,
    ):
        self.anno_path = anno_path
        self.data_path = data_path
        self.mode = mode
        self.data_strategy = data_strategy
        self.output_mode = output_mode
        self.cut_black = cut_black
        self.clip_len = clip_len
        self.frame_sample_rate = frame_sample_rate # 0表示指数级间隔，-1表示随机间隔设置, -2表示递增间隔, used for same sampling rate for weak and strong augmentations
        self.crop_size = crop_size
        self.short_side_size = short_side_size
        self.new_height = new_height
        self.new_width = new_width
        self.keep_aspect_ratio = keep_aspect_ratio
        self.args = args

        self.weak_sample_rate = weak_sample_rate  # 0表示指数级间隔，-1表示随机间隔设置, -2表示递增间隔, used for weak augmentation
        self.strong_sample_rate = strong_sample_rate # 0表示指数级间隔，-1表示随机间隔设置, -2表示递增间隔, used for strong augmentation
        # self.frame_span = self.clip_len * self.frame_sample_rate

        # Augment
        self.aug = False
        self.rand_erase = False
        if self.mode in ["train"]:
            self.aug = True
            if self.args.reprob > 0:  # default: 0.25
                self.rand_erase = True
        self.infos = pickle.load(open(self.anno_path, "rb"))
        self.dataset_samples = self._make_dataset(self.infos)

        self.data_resize = video_transforms.Compose(
            [
                video_transforms.Resize(
                    size=(short_side_size, short_side_size),
                    interpolation="bilinear",
                ),
                # video_transforms.CenterCrop(size=(self.crop_size, self.crop_size)),
            ]
        )
        self.data_transform = video_transforms.Compose(
            [
                volume_transforms.ClipToTensor(),
                video_transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

        self.data_type = self.args.data_type
    
    def _weak_aug_frame(self, buffer):
        """
        Apply weak augmentations (resize, rotation) to each frame in the buffer.
        Assumes buffer shape: (T, H, W, C) where C=channels, T=timesteps, H=height, W=width.
        """
        # Define the weak transformations
        transform = v2.Compose([
            v2.Resize((self.short_side_size, self.short_side_size)),  # Resize each frame
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            v2.RandomRotation(degrees=15)  # Random rotation by up to 15 degrees
        ])

        # Apply the transformations to each frame (T frames)
        augmented_frames = []
        T, H, W, C = buffer.shape  # Unpack buffer dimensions (T = timesteps, H = height, W = width, C = channels)
        for t in range(T):
            frame = buffer[t, :, :, :]  # Extract a single frame (H, W, C)
            
            # Ensure frame is a tensor and convert to float
            if isinstance(frame, np.ndarray):
                frame = torch.tensor(frame, dtype=torch.float32)  # Convert to float32
            else:
                frame = frame.to(dtype=torch.float32)

            frame = frame.permute(2, 0, 1)  # Change from (H, W, C) to (C, H, W) for the transform
            transformed_frame = transform(frame)
            # transformed_frame = transformed_frame.permute(1, 2, 0)  # Convert back to (H, W, C)
            augmented_frames.append(transformed_frame)

        # Stack the augmented frames back into the buffer (C, T, H, W)
        augmented_buffer = torch.stack(augmented_frames, dim=1)  # Stack along the timestep dimension (T)
        
        # Ensure the entire output is in float
        augmented_buffer = augmented_buffer.float()  # Convert the final buffer to float type
        return augmented_buffer


    def _strong_aug_frame(self, buffer):
        """
        Apply strong augmentations (color jitter, Gaussian blur, etc.) to each frame in the buffer.
        Assumes buffer shape: (T, H, W, C) where C=channels, T=timesteps, H=height, W=width.
        """
        # Define the strong transformations
        transform = v2.Compose([
            v2.Resize((self.short_side_size, self.short_side_size)),  # Resize each frame
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        #     v2.ColorJitter(
        #     brightness=0.1,  # Minor brightness adjustment
        #     contrast=0.1,    # Minor contrast adjustment
        #     saturation=0.1,  # Minor saturation adjustment
        #     hue=0.05         # Very small hue shift
        # ),
            v2.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 2.0)),
            v2.RandomAutocontrast(),
            v2.RandomAdjustSharpness(sharpness_factor=0.5),
        ])

        # Apply the transformations to each frame (T frames)
        augmented_frames = []
        T, H, W, C = buffer.shape  # Unpack buffer dimensions (T = timesteps, H = height, W = width, C = channels)
        for t in range(T):
            frame = buffer[t, :, :, :]  # Extract a single frame (H, W, C)
            
            # Ensure frame is a tensor and convert to float
            if isinstance(frame, np.ndarray):
                frame = torch.tensor(frame, dtype=torch.float32)  # Convert to float32
            else:
                frame = frame.to(dtype=torch.float32)

            frame = frame.permute(2, 0, 1)  # Change from (H, W, C) to (C, H, W) for the transform
            transformed_frame = transform(frame)
            # transformed_frame = transformed_frame.permute(1, 2, 0)  # Convert back to (H, W, C)
            augmented_frames.append(transformed_frame)

        # Stack the augmented frames back into the buffer (C, T, H, W)
        augmented_buffer = torch.stack(augmented_frames, dim=1)  # Stack along the timestep dimension (T)
        
        # Ensure the entire output is in float
        augmented_buffer = augmented_buffer.float()  # Convert the final buffer to float type
        return augmented_buffer

    def _strong_aug_frame_svformer(self, buffer):
        # TODO: implement strong augmentation pipeline
        # Example strong augmentation pipeline

        aug_transform = video_transform.create_random_augment(
                input_size=(self.crop_size, self.crop_size),
                auto_augment='rand-m9-n5-mstd0.5-inc1',
                interpolation='bicubic',
            )
                        
        augmented_buffer = []
        # buffer shape: C, T, H, W
        # Converts a torch.*Tensor of shape C x H x W or a numpy ndarray of shape H x W x C to a PIL Image while adjusting the value range depending on the mode.
        # change the order of the frames to T, C, H, W
        buffer = buffer.permute(1, 0, 2, 3)
        buffer = [transforms.ToPILImage()(frame) for frame in buffer]
        for frame in buffer:
            augmented_buffer.append(aug_transform(frame))
            # make the buffer to tensor, with shape C, H, W
        augmented_buffer = [transforms.ToTensor()(img) for img in augmented_buffer]
        return torch.stack(augmented_buffer, dim=1)

    def __getitem__(self, index):
        if self.mode == "unlabelled":
            frames_info = self.dataset_samples[index]
            video_id, frame_id, frames = (
                frames_info["video_id"],
                frames_info["frame_id"],
                frames_info["frames"],
            )

            # # Load frames (online or offline strategy)
            # if self.data_strategy == "online":
            #     buffer, _, sampled_list = self._video_batch_loader(
            #         frames, frame_id, video_id, index, self.cut_black
            #     )  #  C, T, H, W
            #     # print(sampled_list)
            # elif self.data_strategy == "offline":
            #     buffer, _, sampled_list = self._video_batch_loader_for_key_frames(
            #         frames, frame_id, video_id, index, self.cut_black
            #     )  #  C, T, H, W
            # print(buffer.shape)
            # print(sampled_list)
            # # Apply transformations
            # # make buffer tensor
            # buffer = self.data_transform(buffer)
            # strong_augmented_buffer = self._strong_aug_frame_svformer(buffer)

            # identifier = f"{index}_{video_id}_{frame_id}"

            # if self.data_type == 'fp16':
            #     buffer = buffer.to(torch.float16)
            # elif self.data_type == 'bf16':
            #     buffer = buffer.to(torch.bfloat16)
            # return buffer, strong_augmented_buffer, identifier, {}

            if self.data_strategy == "online":
                # video_data_weak, video_data_strong, phase_data, weak_sampled_list, strong_sampled_list
                weak_buffer, strong_buffer, _, weak_sampled_list, strong_sampled_list = self._grouped_video_batch_loader(
                    frames, frame_id, video_id, index, self.cut_black
                )
            print(weak_sampled_list)
            print(strong_sampled_list)
            
            weak_augmented_buffer = self.data_resize(weak_buffer)
            if isinstance(weak_augmented_buffer, list):
                weak_augmented_buffer = np.stack(weak_augmented_buffer, 0)

            weak_augmented_buffer = self.data_transform(weak_augmented_buffer)


            strong_augmented_buffer = self._aug_frame(strong_buffer, self.args)

            


            # Identifier for the frame
            identifier = f"{index}_{video_id}_{frame_id}"
            if self.data_type == 'fp16':
                weak_augmented_buffer = weak_augmented_buffer.to(torch.float16)
                strong_augmented_buffer = strong_augmented_buffer.to(torch.float16)
            elif self.data_type == 'bf16':
                weak_augmented_buffer = weak_augmented_buffer.to(torch.bfloat16)
                strong_augmented_buffer = strong_augmented_buffer.to(torch.bfloat16)
            return weak_augmented_buffer, strong_augmented_buffer, identifier, {}
        
        elif self.mode == "test":
            frames_info = self.dataset_samples[index]
            video_id, frame_id, frames = (
                frames_info["video_id"],
                frames_info["frame_id"],
                frames_info["frames"],
            )
            if self.data_strategy == "online":
                buffer, _, sampled_list = self._video_batch_loader(
                    frames, frame_id, video_id, index, self.cut_black
                )  # T H W C
            elif self.data_strategy == "offline":
                (
                    buffer,
                    _,
                    sampled_list,
                ) = self._video_batch_loader_for_key_frames(
                    frames, frame_id, video_id, index, self.cut_black
                )  # T H W C

            # dim = (int(buffer[0].shape[1] / buffer[0].shape[0] * 300), 300)
            # buffer = [cv2.resize(frame, dim) for frame in buffer]
            # buffer = [self.filter_black(frame) for frame in buffer]
            buffer = self.data_resize(buffer)
            if isinstance(buffer, list):
                buffer = np.stack(buffer, 0)

            buffer = self.data_transform(buffer)
            if self.data_type == 'fp16':
                buffer = buffer.to(torch.float16)
            elif self.data_type == 'bf16':
                buffer = buffer.to(torch.bfloat16)
                
            if len(sampled_list) == len(np.unique(sampled_list)):
                flag = False
            else:
                flag = True

            if self.output_mode == "key_frame":
                if self.data_strategy == "offline":
                    return (
                        buffer,
                        str(index) + "_" + video_id + "_" + str(frame_id),
                        flag,
                    )
                elif self.data_strategy == "online":
                    return (
                        buffer,
                        str(index) + "_" + video_id + "_" + str(frame_id),
                        flag,
                    )
            elif self.output_mode == "all_frame":
                return (
                    buffer,
                    str(index) + "_" + video_id + "_" + str(frame_id),
                    flag,
                )

        else:
            raise NameError(f"mode {self.mode} unknown")

    def filter_black(self, image):
        binary_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, binary_image2 = cv2.threshold(binary_image, 15, 255, cv2.THRESH_BINARY)
        binary_image2 = cv2.medianBlur(
            binary_image2, 19
        )  # filter the noise, need to adjust the parameter based on the dataset
        x = binary_image2.shape[0]
        y = binary_image2.shape[1]

        edges_x = []
        edges_y = []
        for i in range(x):
            for j in range(10, y - 10):
                if binary_image2.item(i, j) != 0:
                    edges_x.append(i)
                    edges_y.append(j)

        if not edges_x:
            return image

        left = min(edges_x)  # left border
        right = max(edges_x)  # right
        width = right - left
        bottom = min(edges_y)  # bottom
        top = max(edges_y)  # top
        height = top - bottom

        pre1_picture = image[left : left + width, bottom : bottom + height]
        return pre1_picture

    def _aug_frame(
        self,
        buffer,
        args,
    ):
        aug_transform = video_transforms.create_random_augment(
            input_size=(self.crop_size, self.crop_size),
            auto_augment=args.aa,
            interpolation=args.train_interpolation,
        )
        # if self.cut_black:
        #     dim = (int(buffer[0].shape[1] / buffer[0].shape[0] * 300), 300)
        #     buffer = [cv2.resize(frame, dim) for frame in buffer]
        #     buffer = [self.filter_black(frame) for frame in buffer]
        #     buffer = [cv2.resize(frame, (250, 250)) for frame in buffer]

        buffer = [transforms.ToPILImage()(frame) for frame in buffer]
        buffer = aug_transform(buffer)

        # for k in range(len(buffer)):
        #     img = cv2.cvtColor(np.asarray(buffer[k]), cv2.COLOR_RGB2BGR)
        #     cv2.imshow(str(k), img)
        #     cv2.waitKey()

        buffer = [transforms.ToTensor()(img) for img in buffer]
        buffer = torch.stack(buffer)  # T C H W
        buffer = buffer.permute(0, 2, 3, 1)  # T H W C

        # T H W C
        buffer = tensor_normalize(buffer, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

        # T H W C -> C T H W.
        buffer = buffer.permute(3, 0, 1, 2)
        # Perform data augmentation.
        scl, asp = (
            [0.7, 1.0],
            [0.75, 1.3333],
        )

        buffer = spatial_sampling(
            buffer,
            spatial_idx=-1,
            min_scale=256,
            max_scale=256,
            crop_size=self.crop_size,
            random_horizontal_flip=True,
            inverse_uniform_sampling=False,
            aspect_ratio=asp,
            scale=scl,
            motion_shift=False,
        )

        if self.rand_erase:
            erase_transform = RandomErasing(
                args.reprob,
                mode=args.remode,
                max_count=args.recount,
                num_splits=args.recount,
                device="cpu",
            )
            buffer = buffer.permute(1, 0, 2, 3)
            buffer = erase_transform(buffer)
            buffer = buffer.permute(1, 0, 2, 3)

        # Vis
        # for k in range(buffer.shape[1]):
        #     img = cv2.cvtColor(np.asarray(buffer[:,k,:,:]).transpose(1,2,0), cv2.COLOR_RGB2BGR)
        #     cv2.imshow(str(k), img)
        #     cv2.waitKey()
        return buffer

    def _make_dataset(self, infos):
        frames = []
        for video_id in infos.keys():
            data = infos[video_id]
            for line_info in data:
                # line format: unique_id, frame_id, video_id, tool_gt, phase_gt, phase_name, fps, frames
                if len(line_info) < 8:
                    raise (
                        RuntimeError(
                            "Video input format is not correct, missing one or more element. %s"
                            % line_info
                        )
                    )
                img_path = os.path.join(
                    self.data_path,
                    "frames",
                    line_info["video_id"] + ".zip",
                    str(line_info["original_frame_id"]).zfill(5) + ".png"
                    if "original_frame_id" in line_info
                    else str(line_info["frame_id"]).zfill(5) + ".png",
                )
                line_info["img_path"] = img_path
                frames.append(line_info)
        return frames
    
    def _grouped_video_batch_loader(self, duration, indice, video_id, index, cut_black):
        offset_value = index - indice
        weak_sample_rate = self.weak_sample_rate  # Define separate weak sample rate
        strong_sample_rate = self.strong_sample_rate  # Define separate strong sample rate

        weak_sampled_list = []
        strong_sampled_list = []

        weak_frame_id_list = []
        strong_frame_id_list = []
        # print(f"Duration: {duration}, indice: {indice}, video_id: {video_id}, index: {index}, cut_black: {cut_black}")

        # Process for weak augmentation
        frame_id = indice # Reset the indice to the original frame_id
        for i, _ in enumerate(range(0, self.clip_len)):
           
            weak_frame_id_list.append(indice)
            
            if weak_sample_rate == -1:
                weak_sample_rate = random.randint(1, 5)
            elif weak_sample_rate == 0:
                weak_sample_rate = 2**i
            elif weak_sample_rate == -2:
                weak_sample_rate = 1 if 2 * i == 0 else 2 * i
                
            if indice - weak_sample_rate >= 0:
                indice -= weak_sample_rate

        weak_sampled_list = sorted([i + offset_value for i in weak_frame_id_list])

        # Process for strong augmentation
        # indice = indice # No resetting of indice for strong augmentation, so it starts from the last frame of weak augmentation
        indice = frame_id
        for i, _ in enumerate(range(0, self.clip_len)):
            strong_frame_id_list.append(indice)
            
            if strong_sample_rate == -1:
                strong_sample_rate = random.randint(1, 5)
            elif strong_sample_rate == 0:
                strong_sample_rate = 2**i
            elif strong_sample_rate == -2:
                strong_sample_rate = 1 if 2 * i == 0 else 2 * i
                
            if indice - strong_sample_rate >= 0:
                indice -= strong_sample_rate

        strong_sampled_list = sorted([i + offset_value for i in strong_frame_id_list])

        # Now load images for weak and strong augmented videos
        weak_sampled_image_list = []
        strong_sampled_image_list = []
        sampled_label_list = []

        for num, image_index in enumerate(weak_sampled_list):
            try:
                image_name = self.dataset_samples[image_index]["img_path"]
                path = image_name.replace("frames", "Cholec80-splits-256px_1fps")
                if cut_black:
                    path = path.replace('frames', 'frames_cutmargin')

                # Load image from the zip path
                zip_path = path.split(".zip")[0] + ".zip"
                zip_basename = os.path.splitext(os.path.basename(zip_path))[0]
                frame_number = int(path.split(".zip")[1][1:].split(".")[0])
                potential_img_paths = {
                    f'projects/0/prjs0797/Cholec80/Cholec80-splits-256px_1fps/{zip_basename}/{zip_basename}_{frame_number:06d}.png',
                    f'{zip_basename}/{zip_basename}_{frame_number:06d}.png'
                }

                for img_path in potential_img_paths:
                    try:
                        image_data = load_image_from_zip(zip_path, img_path)
                        break
                    except RuntimeError:
                        continue
                    else:
                        raise RuntimeError(
                            f"Error occurred in reading frames from video {video_id} at path {img_path}"
                        )

                phase_label = self.dataset_samples[image_index]["phase_gt"]
                weak_sampled_image_list.append(image_data)
                sampled_label_list.append(phase_label)
            except:
                raise RuntimeError(
                    f"Error occurred in reading frames from video {video_id} (Unique_id: {image_index})."
                )

        for num, image_index in enumerate(strong_sampled_list):
            try:
                image_name = self.dataset_samples[image_index]["img_path"]
                path = image_name.replace("frames", "Cholec80-splits-256px_1fps")
                if cut_black:
                    path = path.replace('frames', 'frames_cutmargin')

                # Load image from the zip path
                zip_path = path.split(".zip")[0] + ".zip"
                zip_basename = os.path.splitext(os.path.basename(zip_path))[0]
                frame_number = int(path.split(".zip")[1][1:].split(".")[0])
                potential_img_paths = {
                    f'projects/0/prjs0797/Cholec80/Cholec80-splits-256px_1fps/{zip_basename}/{zip_basename}_{frame_number:06d}.png',
                    f'{zip_basename}/{zip_basename}_{frame_number:06d}.png'
                }

                for img_path in potential_img_paths:
                    try:
                        image_data = load_image_from_zip(zip_path, img_path)
                        break
                    except RuntimeError:
                        continue
                    else:
                        raise RuntimeError(
                            f"Error occurred in reading frames from video {video_id} at path {img_path}"
                        )

                phase_label = self.dataset_samples[image_index]["phase_gt"]
                strong_sampled_image_list.append(image_data)
                sampled_label_list.append(phase_label)
            except:
                raise RuntimeError(
                    f"Error occurred in reading frames from video {video_id} (Unique_id: {image_index})."
                )

        # Convert the lists to numpy arrays
        video_data_weak = np.stack(weak_sampled_image_list)  # Stack weak samples
        video_data_strong = np.stack(strong_sampled_image_list)  # Stack strong samples
        phase_data = np.stack(sampled_label_list)  # Stack phase labels

        return video_data_weak, video_data_strong, phase_data, weak_sampled_list, strong_sampled_list

    def _video_batch_loader(self, duration, indice, video_id, index, cut_black):
        offset_value = index - indice
        frame_sample_rate = self.frame_sample_rate
        sampled_list = []
        frame_id_list = []
        for i, _ in enumerate(range(0, self.clip_len)):
            frame_id = indice
            frame_id_list.append(frame_id)
            if self.frame_sample_rate == -1:
                frame_sample_rate = random.randint(1, 5)
            elif self.frame_sample_rate == 0:
                frame_sample_rate = 2**i
            elif self.frame_sample_rate == -2:
                frame_sample_rate = 1 if 2 * i == 0 else 2 * i
            if indice - frame_sample_rate >= 0:
                indice -= frame_sample_rate
        sampled_list = sorted([i + offset_value for i in frame_id_list])
        sampled_image_list = []
        sampled_label_list = []
        image_name_list = []
        for num, image_index in enumerate(sampled_list):
            try:
                image_name_list.append(self.dataset_samples[image_index]["img_path"])
                path = self.dataset_samples[image_index]["img_path"]
                path = path.replace("frames", "Cholec80-splits-256px_1fps")
                # print(path)
                if cut_black:
                    path = path.replace('frames', 'frames_cutmargin')
                    
                # TODO: check the implementation of load_image_from_zip, also include case when path is not a zip file
                zip_path = path.split(".zip")[0] + ".zip"
                zip_basename = os.path.splitext(os.path.basename(zip_path))[0]
                frame_number = int(path.split(".zip")[1][1:].split(".")[0])
                potential_img_paths = {
                    f'projects/0/prjs0797/Cholec80/Cholec80-splits-256px_1fps/{zip_basename}/{zip_basename}_{frame_number:06d}.png',
                    f'{zip_basename}/{zip_basename}_{frame_number:06d}.png'
                }
                
                for img_path in potential_img_paths:
                    try:
                        image_data = load_image_from_zip(zip_path, img_path)
                        break
                    except RuntimeError:
                        continue
                    else:
                        raise RuntimeError(
                            "Error occured in reading frames {} from video {} of path {} (Unique_id: {}).".format(
                                frame_id_list[num],
                                video_id,
                                img_path,
                                image_index,
                            )
                        )
                phase_label = self.dataset_samples[image_index]["phase_gt"]
                # PIL可视化
                # image_data.show()
                # cv2可视化
                # img = cv2.cvtColor(np.asarray(image_data), cv2.COLOR_RGB2BGR)
                # cv2.imshow(str(num), img)
                # cv2.waitKey()
                sampled_image_list.append(image_data)
                sampled_label_list.append(phase_label)
            except:
                raise RuntimeError(
                    "Error occured in reading frames {} from video {} of path {} (Unique_id: {}).".format(
                        frame_id_list[num],
                        video_id,
                        self.dataset_samples[image_index]["img_path"],
                        image_index,
                    )
                )
        video_data = np.stack(sampled_image_list)
        phase_data = np.stack(sampled_label_list)

        return video_data, phase_data, sampled_list

    def _video_batch_loader_for_key_frames(self, duration, timestamp, video_id, index, cut_black):
        # 永远控制的只有对应帧序号和整个视频序列有效视频数目，不受采样FPS影响，根据标签映射回对应image path
        # 当前视频内帧序号为timestamp,
        # 当前数据集内帧序号为index
        # 为了保证偶数输入的前序帧以及后续帧数目保持一致，中间double了关键帧
        # 如果为奇数，则中间帧位于中间，但是3D卷积不适用于偶数kernel及stride
        right_len = self.clip_len // 2
        left_len = self.clip_len - right_len
        offset_value = index - timestamp

        # load right
        right_sample_rate = self.frame_sample_rate
        cur_t = timestamp
        right_frames = []
        if right_len == left_len:
            for i, _ in enumerate(range(0, right_len)):
                right_frames.append(cur_t)
                if self.frame_sample_rate == -1:
                    right_sample_rate = random.randint(1, 5)
                elif self.frame_sample_rate == 0:
                    right_sample_rate = 2**i
                elif self.frame_sample_rate == -2:
                    right_sample_rate = 1 if 2 * i == 0 else 2 * i
                if cur_t + right_sample_rate <= duration:
                    cur_t += right_sample_rate
        else:
            for i, _ in enumerate(range(0, right_len)):
                if self.frame_sample_rate == -1:
                    right_sample_rate = random.randint(1, 5)
                elif self.frame_sample_rate == 0:
                    right_sample_rate = 2**i
                elif self.frame_sample_rate == -2:
                    right_sample_rate = 1 if 2 * i == 0 else 2 * i
                if cur_t + right_sample_rate <= duration:
                    cur_t += right_sample_rate
                right_frames.append(cur_t)

        # load left
        left_sample_rate = self.frame_sample_rate
        cur_t = timestamp
        left_frames = []
        for j, _ in enumerate(range(0, left_len)):
            left_frames = [cur_t] + left_frames
            if self.frame_sample_rate == -1:
                left_sample_rate = random.randint(1, 5)
            elif self.frame_sample_rate == 0:
                left_sample_rate = 2**j
            elif self.frame_sample_rate == -2:
                left_sample_rate = 1 if 2 * j == 0 else 2 * j
            if cur_t - left_sample_rate >= 0:
                cur_t -= left_sample_rate

        frame_id_list = left_frames + right_frames
        assert len(frame_id_list) == self.clip_len
        sampled_list = [i + offset_value for i in frame_id_list]
        sampled_image_list = []
        sampled_label_list = []
        image_name_list = []
        for num, image_index in enumerate(sampled_list):
            try:
                image_name_list.append(self.dataset_samples[image_index]["img_path"])
                path = self.dataset_samples[image_index]["img_path"]
                if cut_black:
                    path = path.replace('frames', 'frames_cutmargin')
                image_data = Image.open(path)
                phase_label = self.dataset_samples[image_index]["phase_gt"]
                # PIL可视化
                # image_data.show()
                # cv2可视化
                # img = cv2.cvtColor(np.asarray(image_data), cv2.COLOR_RGB2BGR)
                # cv2.imshow(str(num), img)
                # cv2.waitKey()
                sampled_image_list.append(image_data)
                sampled_label_list.append(phase_label)
            except:
                raise RuntimeError(
                    "Error occured in reading frames {} from video {} of path {} (Unique_id: {}).".format(
                        frame_id_list[num],
                        video_id,
                        self.dataset_samples[image_index]["img_path"],
                        image_index,
                    )
                )
        video_data = np.stack(sampled_image_list)
        phase_data = np.stack(sampled_label_list)
        return video_data, phase_data, sampled_list

    def __len__(self):
        return len(self.dataset_samples)


def build_dataset(is_train, test_mode, fps, args):
    if args.data_set == "Cholec80":
        mode = None
        anno_path = None
        if is_train is True:
            mode = "train"
            anno_path = os.path.join(
                args.data_path, "labels_pkl", mode, fps + "train.pickle"
            )
        elif test_mode is True:
            mode = "test"
            anno_path = os.path.join(
                args.data_path, "labels_pkl", mode, fps + "test.pickle"
            )
        else:
            mode = "val"
            anno_path = os.path.join(args.data_path, "labels_pkl", mode, fps + "val.pickle")

        dataset = PhaseDataset_Cholec80(
            anno_path=anno_path,
            data_path=args.data_path,
            mode=mode,
            data_strategy="online",
            output_mode="all_frame",
            cut_black=False,
            clip_len=8,
            frame_sample_rate=4,  # 0表示指数级间隔，-1表示随机间隔设置, -2表示递增间隔
            keep_aspect_ratio=True,
            crop_size=args.input_size,
            short_side_size=args.short_side_size,
            new_height=256,
            new_width=320,
            args=args,
        )
        nb_classes = 13
    assert nb_classes == args.nb_classes
    print("%s %s - %s : Number of the class = %d" % ("Cholec80", mode, fps, args.nb_classes))

    return dataset, nb_classes

def plot_data(data1, data2, is_bgr=False):
    """
    Plots data1 and data2 together in a grid with frames displayed side by side.
    Args:
        data1 (tensor): Tensor of shape [C, T, H, W], representing the first set of frames.
        data2 (tensor): Tensor of shape [C, T, H, W], representing the second set of frames.
        is_bgr (bool): Whether the input data is in BGR format. Default: False.
    """
    frames_0 = data1  # Shape: [C, T, H, W]
    frames_1 = data2  # Shape: [C, T, H, W]

    num_frames = frames_0.shape[1]  # Number of frames (T)
    fig, axs = plt.subplots(2, num_frames, figsize=(num_frames * 2, 6))

    for i in range(num_frames):
        # Plot the i-th frame from data1
        frame_0 = frames_0[:, i, :, :].permute(1, 2, 0).cpu().numpy()  # Convert to (H, W, C)
        if is_bgr:
            frame_0 = frame_0[:, :, ::-1]  # Convert RGB to BGR
        frame_0 = (frame_0 - frame_0.min()) / (frame_0.max() - frame_0.min())  # Normalize
        axs[0, i].imshow(frame_0)
        axs[0, i].axis('off')

        # Plot the i-th frame from data2
        frame_1 = frames_1[:, i, :, :].permute(1, 2, 0).cpu().numpy()  # Convert to (H, W, C)
        if is_bgr:
            frame_1 = frame_1[:, :, ::-1]  # Convert RGB to BGR
        frame_1 = (frame_1 - frame_1.min()) / (frame_1.max() - frame_1.min())  # Normalize
        axs[1, i].imshow(frame_1)
        axs[1, i].axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    from argparse import Namespace


    # opts, ds_init = get_args()
    opts = Namespace()
    opts.data_path = "/projects/0/prjs0797/Cholec80"
    opts.data_set = "Cholec80"
    opts.data_strategy = "online"
    opts.output_mode = "key_frame"
    opts.sampling_rate = 4
    # TODO: check the implementation of get_args
    opts.reprob = 0.25
    opts.aa= "rand-m7-n4-mstd0.5-inc1"
    opts.train_interpolation = "bicubic"
    opts.remode = "pixel"
    opts.recount = 1
    opts.data_type = 'fp32'
    print(opts)

    dataset = PhaseDataset_Cholec80_unlabelled(
        anno_path=os.path.join(opts.data_path, "labels_pkl", "unlabelled", "2-10-1fpsunlabelled.pickle"),
        data_path=opts.data_path,
        mode="unlabelled",
        data_strategy="online",
        output_mode="key_frame",
        cut_black=False,
        clip_len=8,
        weak_sample_rate=2,  # 0表示指数级间隔，-1表示随机间隔设置, -2表示递增间隔, used for weak augmentation
        strong_sample_rate=-1,  # 0表示指数级间隔，-1表示随机间隔设置, -2表示递增间隔, used for strong augmentation
        frame_sample_rate=None,
        crop_size=224,
        short_side_size=224,
        new_height=224,
        new_width=224,
        keep_aspect_ratio=True,
        args=opts,
    )

    print(len(dataset))
    data = dataset[3800]
    print(data[0].shape, data[1].shape, data[2], data[3])
    # data[0] and data[1] have shape [C, T, H, W] now tensors, need to be converted to numpy arrays for plotting
    data1= data[0].cpu()
    data2= data[1].cpu()
    plot_data(data1, data2, is_bgr=True)