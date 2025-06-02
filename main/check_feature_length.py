import os 
import numpy as np

feature_folder = '/projects/0/prjs0797/Yiping/SVFormer/output/20241213-feature/timesformer_base/prediction/features'
annotation_folder = '/projects/0/prjs0797/RAMIE_data/phase_annotations_v3_1fps'

# check if they have the same length
for video in os.listdir(feature_folder):
    if video.endswith('.npy'):
        video_name = video.split('.')[0]
        feature_path = os.path.join(feature_folder, video)
        annotation_path = os.path.join(annotation_folder, video_name + '-phase.txt')
        feature = np.load(feature_path)
        # read annotation and skip the first line
        with open(annotation_path, 'r') as f:
            annotation = f.readlines()[1:]
        if len(feature) != len(annotation):
            print(f'{video_name} has different length of feature and annotation')
            print(f'feature length: {len(feature)}')
            print(f'annotation length: {len(annotation)}')
            print('-----------------------------------')

