# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
from .build import MODEL_REGISTRY, build_model  # noqa
from .custom_video_model_builder import *  # noqa
from .video_model_builder import ResNet, SlowFast # noqa
# from .swin import Swin_tiny, Swin_slowfast
# from .r3d import ResNet3d
from .swin_transformer import video_swin_mix
from .vit_endo_fm import vit_base_patch16_224_mix_endofm, vit_base_patch16_224_endofm