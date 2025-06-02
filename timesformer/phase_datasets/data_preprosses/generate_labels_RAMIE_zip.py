import numpy as np
import os
import cv2
import pickle
from tqdm import tqdm
import zipfile

def main():
    ROOT_DIR = "/projects/0/prjs0797/RAMIE_data/"
    VIDEO_NAMES = os.listdir(os.path.join(ROOT_DIR, 'RAMIE-splits-256px_1fps'))
    VIDEO_NAMES = sorted([x for x in VIDEO_NAMES if "DS" not in x])
    video_id2frames = dict()

    # TRAIN_NUMBERS = np.arange(1,11).tolist()
    # VAL_NUMBERS = np.arange(11,15).tolist()
    # TEST_NUMBERS = np.arange(15,22).tolist()
    split_number = 1
    split_dict = {}
    # for split in ['train', 'val', 'test']:
    for split in ['train']:
        with open(os.path.join(ROOT_DIR, 'splits', f'{split}6.split{split_number}.bundle'), 'rb') as f:
            split_dict[split] = [name.decode('utf-8').split('.')[0] for name in f.readlines()]
    for split in ['val', 'test']:
        with open(os.path.join(ROOT_DIR, 'splits', f'{split}.split{split_number}.bundle'), 'rb') as f:
            split_dict[split] = [name.decode('utf-8').split('.')[0] for name in f.readlines()]
    TRAIN_NUMBERS = split_dict['train']
    print(TRAIN_NUMBERS)
    VAL_NUMBERS = split_dict['val']
    print(VAL_NUMBERS)
    TEST_NUMBERS = split_dict['test']
    print(TEST_NUMBERS)

    TRAIN_FRAME_NUMBERS = 0
    VAL_FRAME_NUMBERS = 0
    TEST_FRAME_NUMBERS = 0

    train_pkl = dict()
    val_pkl = dict()
    test_pkl = dict()

    unique_id = 0
    unique_id_train = 0
    unique_id_val = 0
    unique_id_test = 0

    id2phase = {
    0: "1", 
    1: "2", 
    2: "3", 
    3: "4", 
    4: "5", 
    5: "6", 
    6: "7", 
    7: "8", 
    8: "9", 
    9: "10", 
    10: "11", 
    11: "12", 
    12: "13"
}

    skipping_phases = []

    for video_id in VIDEO_NAMES:
        # Remove the '.zip' extension from video_id
        video_id = video_id.rstrip('.zip')
        # Convert the video_id to an integer if necessary
        vid_id = str(video_id)
        if vid_id in TRAIN_NUMBERS:
            unique_id = unique_id_train
        elif vid_id in VAL_NUMBERS:
            unique_id = unique_id_val
        elif vid_id in TEST_NUMBERS:
            unique_id = unique_id_test

        # 总帧数(frames)
        video_path = os.path.join(ROOT_DIR, "RAMIE-splits-256px_1fps", video_id+".zip")
        is_zip = video_path.lower().endswith('.zip')
        
        frames_list = []

        # Handling ZIP file
        if is_zip:
            with zipfile.ZipFile(video_path, 'r') as zfile:
                # Extract frames and store frame names in frames_list
                frames_list = [f for f in zfile.namelist() if f.endswith('.png') or f.endswith('.jpg')]
                frames_list.sort()  # Sort to maintain frame order if needed
        else:
            # Handling regular directory with frames
            frames_list = os.listdir(video_path)
            frames_list = [f for f in frames_list if f.endswith('.png') or f.endswith('.jpg')]
            frames_list.sort()  # Sort to maintain frame order


        # 打开Label文件
        phase_path = os.path.join(ROOT_DIR, 'phase_annotations_v4_1fps', video_id + '-phase.txt')
        phase_file = open(phase_path, 'r')
        phase_results = phase_file.readlines()[1:]

        frame_infos = list()
        frame_id_ = 0 # 0-indexed frame id
        for frame_id in tqdm(range(0, len(frames_list))):
            # TODO: check sampling
            if frame_id % 1 != 0:
                continue

            info = dict()
            info['unique_id'] = unique_id
            info['frame_id'] = frame_id_
            info['original_frame_id'] = frame_id
            info['video_id'] = video_id
            info['tool_gt'] = None
            info['frames'] = len(frames_list)
            phase = phase_results[frame_id].strip().split()
            assert int(phase[0]) == frame_id
            phase_id = int(phase[1])
            # add this line as the ground truth is 1-indexed
            phase_id = phase_id - 1  
            info['phase_gt'] = phase_id
            info['phase_name'] = id2phase[phase_id]
            info['fps'] = 1
            if phase_id in skipping_phases:
                continue
            else: 
                frame_infos.append(info)
            unique_id += 1
            frame_id_ += 1
        
        if vid_id in TRAIN_NUMBERS:
            train_pkl[video_id] = frame_infos
            TRAIN_FRAME_NUMBERS += len(frames_list)
            unique_id_train = unique_id
        elif vid_id in VAL_NUMBERS:
            val_pkl[video_id] = frame_infos
            VAL_FRAME_NUMBERS += len(frames_list)
            unique_id_val = unique_id
        elif vid_id in TEST_NUMBERS:
            test_pkl[video_id] = frame_infos
            TEST_FRAME_NUMBERS += len(frames_list)
            unique_id_test = unique_id
        
        # store video_id and length of frames in a dictionary
        video_id2frames[video_id] = len(frames_list)

    
    train_save_dir = os.path.join(ROOT_DIR, 'labels_pkl', 'train')
    os.makedirs(train_save_dir, exist_ok=True)
    with open(os.path.join(train_save_dir, '1-6-1fpstrain_v4.pickle'), 'wb') as file:
        pickle.dump(train_pkl, file)

    # val_save_dir = os.path.join(ROOT_DIR, 'labels_pkl', 'val')
    # os.makedirs(val_save_dir, exist_ok=True)
    # with open(os.path.join(val_save_dir, '1fpsval_v4.pickle'), 'wb') as file:
    #     pickle.dump(val_pkl, file)

    # test_save_dir = os.path.join(ROOT_DIR, 'labels_pkl', 'test')
    # os.makedirs(test_save_dir, exist_ok=True)
    # with open(os.path.join(test_save_dir, '1fpstest_v4.pickle'), 'wb') as file:
    #     pickle.dump(test_pkl, file)


    print('TRAIN Frams', TRAIN_FRAME_NUMBERS, unique_id_train)
    print('VAL Frams', VAL_FRAME_NUMBERS, unique_id_val)
    print('TEST Frams', TEST_FRAME_NUMBERS, unique_id_test) 
    print(video_id2frames)
if __name__ == '__main__':
    main()