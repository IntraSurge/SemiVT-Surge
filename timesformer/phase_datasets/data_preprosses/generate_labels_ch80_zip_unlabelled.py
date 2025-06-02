import numpy as np
import os
import pickle
from tqdm import tqdm
import zipfile

def main():
    ROOT_DIR = "/projects/0/prjs0797/Cholec80"
    FRAMES_DIR = os.path.join(ROOT_DIR, '/projects/0/prjs0797/Cholec80/Cholec80-splits-256px_1fps')
    OUTPUT_DIR = os.path.join(ROOT_DIR, 'labels_pkl', 'unlabelled')
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    VIDEO_NAMES = sorted([x for x in os.listdir(FRAMES_DIR) if "DS" not in x])

    frame_data = dict()
    unique_id = 0

    with open(os.path.join(ROOT_DIR, 'splits', 'unlabelled12.split1.bundle'), 'rb') as f:
        UNLABELLED_NUMBERS = [name.decode('utf-8').split('.')[0] for name in f.readlines()]
    print(UNLABELLED_NUMBERS)


    for video_name in VIDEO_NAMES:
        # Remove the '.zip' extension from the video name
        video_id = video_name.rstrip('.zip')
        if video_id in UNLABELLED_NUMBERS:
            video_path = os.path.join(FRAMES_DIR, video_name)
            is_zip = video_path.lower().endswith('.zip')

            # Get the list of frames
            frames_list = []
            if is_zip:
                with zipfile.ZipFile(video_path, 'r') as zfile:
                    frames_list = [f for f in zfile.namelist() if f.endswith('.png') or f.endswith('.jpg')]
                    frames_list.sort()  # Maintain frame order
            else:
                frames_list = os.listdir(video_path)
                frames_list = [f for f in frames_list if f.endswith('.png') or f.endswith('.jpg')]
                frames_list.sort()  # Maintain frame order

            frame_infos = []
            frame_id_ = 0  # 0-indexed frame ID
            for frame_id in tqdm(range(len(frames_list)), desc=f"Processing {video_id}"):
                info = {
                    'unique_id': unique_id,
                    'frame_id': frame_id_,
                    'original_frame_id': frame_id,
                    'video_id': video_id,
                    'tool_gt': None,  # Unlabeled data, set to None
                    'frames': len(frames_list),
                    'phase_gt': None,  # Unlabeled data, set to None
                    'phase_name': None,  # Unlabeled data, set to None
                    'fps': 1,  # Assumes 1 fps for all videos
                }
                frame_infos.append(info)
                unique_id += 1
                frame_id_ += 1

            frame_data[video_id] = frame_infos

    # Save the processed information for all videos in a single pickle file
    output_file = os.path.join(OUTPUT_DIR, '1-12-1fpsunlabelled.pickle')
    with open(output_file, 'wb') as file:
        pickle.dump(frame_data, file)

    print(f"Processed {len(VIDEO_NAMES)} videos.")
    print(f"Data saved to {output_file}")

if __name__ == '__main__':
    main()
