import numpy as np
import os
import cv2
import pickle
from tqdm import tqdm
import zipfile

def main():
    ROOT_DIR = "/projects/0/prjs0797/Cholec80"
    VIDEO_NAMES = os.listdir('/projects/0/prjs0797/Cholec80/Cholec80-splits-256px_1fps')
    VIDEO_NAMES = sorted([x.split('.')[0]+'.mp4' for x in VIDEO_NAMES if '.zip' in x])
    # TRAIN_NUMBERS = np.arange(1,41).tolist()
    # TEST_NUMBERS = np.arange(41,81).tolist()

    split_number = 2
    split_dict = {}
    # for split in ['train', 'val', 'test']:
    for split in ['train']:
        with open(os.path.join(ROOT_DIR, 'splits', f'{split}5.split{split_number}.bundle'), 'rb') as f:
            split_dict[split] = [name.decode('utf-8').split('.')[0] for name in f.readlines()]
    for split in ['val', 'test']:
        with open(os.path.join(ROOT_DIR, 'splits', f'{split}.split1.bundle'), 'rb') as f:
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

    phase2id = {'Preparation': 0, 'CalotTriangleDissection': 1, 'ClippingCutting': 2, 'GallbladderDissection': 3, 
                'GallbladderPackaging': 4, 'CleaningCoagulation': 5, 'GallbladderRetraction': 6}

    for video_name in VIDEO_NAMES:
        video_id = video_name.replace('.mp4', '')
        vid_id = str(video_name.replace('.mp4', ''))
        if vid_id in TRAIN_NUMBERS:
            unique_id = unique_id_train
            print('train', vid_id, unique_id)
        elif vid_id in VAL_NUMBERS:
            print('val', vid_id, unique_id)
            unique_id = unique_id_val
        elif vid_id in TEST_NUMBERS:
            print('test', vid_id, unique_id)
            unique_id = unique_id_test
        else:
            print('not in any split', vid_id)
            continue

        # # 打开视频文件
        # vidcap = cv2.VideoCapture(os.path.join(ROOT_DIR, './videos/' + video_name))
        # # 帧率(frames per second)
        # fps = vidcap.get(cv2.CAP_PROP_FPS)
        # if fps != 25:
        #     print(video_name, 'not at 25fps', fps)
        # 总帧数(frames)
        video_path = os.path.join(ROOT_DIR, "Cholec80-splits-256px_1fps", video_id+".zip")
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
        print(video_id, len(frames_list))
        # 打开Label文件
        tool_path = os.path.join(ROOT_DIR, 'tool_annotations', video_name.replace('.mp4', '-tool.txt'))
        tool_file = open(tool_path, 'r')
        tool = tool_file.readline().strip().split()
        tool_name = tool[1:]
        tool_dict = dict()
        while tool:
            tool = tool_file.readline().strip().split()
            if len(tool) > 0:
                tool = list(map(int, tool))
                tool_dict[str(tool[0])] = tool[1:]

        phase_path = os.path.join(ROOT_DIR, 'phase_annotations', video_name.replace('.mp4', '-phase.txt'))
        phase_file = open(phase_path, 'r')
        phase_results = phase_file.readlines()[1:]
        print(len(phase_results))
        print(len(frames_list))

        frame_infos = list()
        frame_id_ = 0 
        for frame_id in tqdm(range(0, len(frames_list))): 
            info = dict()
            info['unique_id'] = unique_id
            info['frame_id'] = frame_id_
            info['original_frame_id'] = frame_id
            info['video_id'] = video_id

            # TODO: check if the frame_id is correct
            # Assuming frame_id corresponds to the extracted frame index (1 FPS)
            adjusted_frame_id = frame_id * 25

            # Access the ground truth for the adjusted frame ID
            if str(adjusted_frame_id) in tool_dict:
                info['tool_gt'] = tool_dict[str(adjusted_frame_id)]
            else:
                info['tool_gt'] = None  # Assign None if the adjusted frame ID is not found

            # Validate the phase results for the adjusted frame ID
            phase = phase_results[adjusted_frame_id].strip().split()

            # Ensure the adjusted frame ID matches the annotation's frame ID
            assert int(phase[0]) == adjusted_frame_id, (
                f"Mismatch: phase[0] ({phase[0]}) != adjusted_frame_id ({adjusted_frame_id})"
            )
            phase_id = phase2id[phase[1]]
            info['phase_gt'] = phase_id
            info['phase_name'] = phase[1]
            info['fps'] = 1
            info['original_frames'] = int(frame_id)
            info['frames'] = len(frames_list)
            # info['tool_names'] = tool_name
            info['phase_name'] = phase[1]
            frame_infos.append(info)
            unique_id += 1
            frame_id_ += 1
        
        vid_id = str(video_name.replace('.mp4', ''))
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

    train_save_dir = os.path.join(ROOT_DIR, 'labels_pkl', 'train')
    os.makedirs(train_save_dir, exist_ok=True)
    with open(os.path.join(train_save_dir, '2-5-1fpstrain.pickle'), 'wb') as file:
        pickle.dump(train_pkl, file)

    # test_save_dir = os.path.join(ROOT_DIR, 'labels_pkl', 'test')
    # os.makedirs(test_save_dir, exist_ok=True)
    # with open(os.path.join(test_save_dir, '1fpstest.pickle'), 'wb') as file:
    #     pickle.dump(test_pkl, file)

    # val_save_dir = os.path.join(ROOT_DIR, 'labels_pkl', 'val')
    # os.makedirs(val_save_dir, exist_ok=True)
    # with open(os.path.join(val_save_dir, '1fpsval.pickle'), 'wb') as file:
    #     pickle.dump(val_pkl, file)


    print('TRAIN Frams', TRAIN_FRAME_NUMBERS, unique_id_train)
    print('VAL Frams', VAL_FRAME_NUMBERS, unique_id_val)
    print('TEST Frams', TEST_FRAME_NUMBERS, unique_id_test)

if __name__ == '__main__':
    main()