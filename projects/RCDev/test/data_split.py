'''
    FlexRadar dataset split methods
'''

import os
import numpy as np
import pandas as pd


def split_v1(root_dataset, root_output, train_ratio=3, valid_ratio=1, test_ratio=0):
    print('=' * 100)
    print('Split the dataset with method v1')

    path_train = os.path.join(root_output, 'train.txt')
    path_valid = os.path.join(root_output, 'valid.txt')
    path_trainval = os.path.join(root_output, 'trainval.txt')
    path_test = os.path.join(root_output, 'test.txt')
    path_mapping = os.path.join(root_output, 'mapping.csv')

    # create mapping
    if not os.path.exists(path_mapping):
        create_mapping(root_dataset, path_mapping)
        print(f'Create mapping file at {path_mapping}')

    valid_groups = get_valid_groups(root_dataset=root_dataset)

    '''
        每天总帧数的
            约 train_ratio / (train_ratio + valid_ratio + test_ratio) 用于训练集，
            约 valid_ratio / (train_ratio + valid_ratio + test_ratio) 用于验证集，
            约  test_ratio / (train_ratio + valid_ratio + test_ratio) 用于测试集
            保证不分割一个group中的frames，分别存在于训练集/验证集/测试集中
        日期      地点    时间
        201217    舟山    傍晚
        201219    舟山    夜晚
        201220    舟山    白天
        201221    舟山    白天
        201223    舟山    夜晚
        201224    舟山    白天
    '''
    groups_train, groups_valid, groups_test, cnt_frames_train, cnt_frames_valid, cnt_frames_test = split_sets(
        root_dataset=root_dataset,
        groups=valid_groups,
        train_ratio=train_ratio,
        valid_ratio=valid_ratio,
        test_ratio=test_ratio
    )

    '''use mapping and dump splited results to txt'''
    # load mapping
    mapping = pd.read_csv(path_mapping, names=['mapping_ids', 'paths'], dtype='string')

    # get frames' mapping_id in each set
    mapping_ids_train = []
    mapping_ids_valid = []
    mapping_ids_trainval = []
    mapping_ids_test = []
    for group in groups_train:
        frames = os.listdir(os.path.join(root_dataset, group))
        frames.sort()
        for frame in frames:
            path = os.path.join(group, frame)
            mapping_id = mapping[mapping['paths'] == path]['mapping_ids'].values[0]
            mapping_ids_train.append(mapping_id)
            mapping_ids_trainval.append(mapping_id)

    for group in groups_valid:
        frames = os.listdir(os.path.join(root_dataset, group))
        frames.sort()
        for frame in frames:
            path = os.path.join(group, frame)
            mapping_id = mapping[mapping['paths'] == path]['mapping_ids'].values[0]
            mapping_ids_valid.append(mapping_id)
            mapping_ids_trainval.append(mapping_id)

    for group in groups_test:
        frames = os.listdir(os.path.join(root_dataset, group))
        frames.sort()
        for frame in frames:
            path = os.path.join(group, frame)
            mapping_id = mapping[mapping['paths'] == path]['mapping_ids'].values[0]
            mapping_ids_test.append(mapping_id)

    # dump to txt
    with open(path_train, 'w') as f:
        f.writelines([line + '\n' for line in mapping_ids_train])

    with open(path_valid, 'w') as f:
        f.writelines([line + '\n' for line in mapping_ids_valid])

    with open(path_trainval, 'w') as f:
        f.writelines([line + '\n' for line in mapping_ids_trainval])

    with open(path_test, 'w') as f:
        f.writelines([line + '\n' for line in mapping_ids_test])


def create_mapping(root_dataset, output_path):
    groups = os.listdir(root_dataset)
    groups.sort()

    # dates = []
    # group_idxs = []
    # modes = []
    # frame_idxs = []
    paths = []
    mapping_ids = []
    cnt = 0
    for i, group in enumerate(groups):
        # date = group.split('_')[0]
        # group_idx = int(group.split('_')[1].replace('group', ''))
        # mode = group.split('_')[2]

        frames = os.listdir(os.path.join(root_dataset, group))
        frames.sort()

        for j, frame in enumerate(frames):
            frame_idx = int(frame.replace('frame', ''))
            path = os.path.join(group, frame)
            mapping_id = '{:>06d}'.format(cnt)

            # dates.append(date)
            # group_idxs.append(group_idx)
            # modes.append(mode)
            # frame_idxs.append(frame_idx)
            paths.append(path)
            mapping_ids.append(mapping_id)

            cnt += 1

    mapping = pd.DataFrame({
        'mapping_ids': pd.Series(mapping_ids, dtype='string'),
        'paths': pd.Series(paths, dtype='string'),
        # 'dates': pd.Series(dates, dtype='string'),
        # 'group_idxs': pd.Series(group_idxs, dtype='int64'),
        # 'modes': pd.Series(modes, dtype='string'),
        # 'frame_idxs': pd.Series(frame_idxs, dtype='int64')
    })

    mapping.to_csv(output_path, index=False, header=False)


def get_valid_groups(root_dataset):
    groups = os.listdir(root_dataset)
    groups.sort()

    valid_groups = [group for group in groups if 'mixmode' not in group]
    valid_groups.sort()

    return valid_groups


def split_sets(root_dataset, groups, train_ratio, valid_ratio, test_ratio):
    groups_train = []
    cnt_frames_train = 0
    groups_valid = []
    cnt_frames_valid = 0
    groups_test = []
    cnt_frames_test = 0

    # split groups by date
    splited_groups = {}
    for group in groups:
        date = group.split('_')[0]
        if date not in splited_groups.keys():
            splited_groups[date] = []
        splited_groups[date].append(group)

    # split groups in single date
    for date, groups_in_single_date in splited_groups.items():
        (this_groups_train, this_groups_valid, this_groups_test,
         this_cnt_frames_train, this_cnt_frames_valid, this_cnt_frames_test) = split_groups_in_single_date(
            root_dataset=root_dataset,
            date=date,
            groups=groups_in_single_date,
            train_ratio=train_ratio,
            valid_ratio=valid_ratio,
            test_ratio=test_ratio
        )
        groups_train.extend(this_groups_train)
        groups_valid.extend(this_groups_valid)
        groups_test.extend(this_groups_test)
        cnt_frames_train += this_cnt_frames_train
        cnt_frames_valid += this_cnt_frames_valid
        cnt_frames_test += this_cnt_frames_test

    print(f'Split results:')
    print(f'train: {len(groups_train)} groups, {cnt_frames_train} frames')
    print(f'valid: {len(groups_valid)} groups, {cnt_frames_valid} frames')
    print(f'test: {len(groups_test)} groups, {cnt_frames_test} frames')

    return groups_train, groups_valid, groups_test, cnt_frames_train, cnt_frames_valid, cnt_frames_test


def split_groups_in_single_date(root_dataset, date, groups, train_ratio, valid_ratio, test_ratio):
    # calculate total number of labeled frames
    num_frames = np.array(
        [len(os.listdir(os.path.join(root_dataset, group))) for group in groups],
        dtype=np.int64
    )
    num_frames_sum = num_frames.sum()

    # desired number of frames in each set
    num_frames_train = round(num_frames_sum * train_ratio / (train_ratio + valid_ratio + test_ratio))
    num_frames_valid = round(num_frames_sum * valid_ratio / (train_ratio + valid_ratio + test_ratio))
    num_frames_test = round(num_frames_sum * test_ratio / (train_ratio + valid_ratio + test_ratio))

    num_frames_cumulative_sum = np.cumsum(num_frames)

    start_train = 0
    end_train = np.where(num_frames_cumulative_sum >= num_frames_train)[0][0] + 1

    start_valid = end_train
    end_valid = np.where(num_frames_cumulative_sum >= (num_frames_train + num_frames_valid))[0][0] + 1

    start_test = end_valid
    end_test = len(groups)

    # splited results
    groups_train = groups[start_train:end_train]
    groups_valid = groups[start_valid:end_valid]
    groups_test = groups[start_test:end_test]

    # actual number of frames in each set
    cnt_frames_train = num_frames_cumulative_sum[end_train - 1]
    cnt_frames_valid = num_frames_cumulative_sum[end_valid - 1] - num_frames_cumulative_sum[end_train - 1]
    cnt_frames_test = num_frames_cumulative_sum[end_test - 1] - num_frames_cumulative_sum[end_valid - 1]

    print(
        f'{num_frames_sum} frames in {date}, split them to train({cnt_frames_train}), valid({cnt_frames_valid}), test({cnt_frames_test})')

    return groups_train, groups_valid, groups_test, cnt_frames_train, cnt_frames_valid, cnt_frames_test


def split_v2(dataset_root, output_root, rate=2):
    print('=' * 100)
    print('Split the dataset with method v2')

    train = []
    val = []
    trainval = []
    test = []
    mapping = []
    idx = 0

    group_folders = os.listdir(dataset_root)
    group_folders.sort()

    for group_folder in group_folders:
        if 'mixmode' in group_folder:
            continue

        group_path = os.path.join(dataset_root, group_folder)
        frame_folders = os.listdir(group_path)
        frame_folders.sort()

        num_for_training = len(frame_folders) * rate // (rate + 1)
        for i, frame_folder in enumerate(frame_folders):
            mapping_name = f'{idx:06d}'
            mapping.append(f'{mapping_name} {group_folder}/{frame_folder}')

            if i <= num_for_training:
                train.append(mapping_name)
            else:
                val.append(mapping_name)
                # test.append(mapping_name)
            trainval.append(mapping_name)

            # increment the index
            idx += 1

    print(f'num_train: {len(train)}')
    print(f'num_val: {len(val)}')
    print(f'num_trainval: {len(trainval)}')
    print(f'num_test: {len(test)}')
    print(f'train/val: {len(train) / len(val):.2f}')

    output_root = os.path.join(output_root, 'ImageSets')
    if not os.path.exists(output_root):
        os.makedirs(output_root)

    with open(os.path.join(output_root, 'train.txt'), 'w') as f:
        for item in train:
            f.write(item + '\n')
    print(f'save {os.path.join(output_root, "train.txt")}')

    with open(os.path.join(output_root, 'val.txt'), 'w') as f:
        for item in val:
            f.write(item + '\n')
    print(f'save {os.path.join(output_root, "val.txt")}')

    with open(os.path.join(output_root, 'trainval.txt'), 'w') as f:
        for item in trainval:
            f.write(item + '\n')
    print(f'save {os.path.join(output_root, "trainval.txt")}')

    with open(os.path.join(output_root, 'test.txt'), 'w') as f:
        for item in test:
            f.write(item + '\n')
    print(f'save {os.path.join(output_root, "test.txt")}')

    with open(os.path.join(output_root, 'mapping.txt'), 'w') as f:
        for item in mapping:
            f.write(item + '\n')


def split_v3(dataset_root, output_root, rate=1):
    print('=' * 100)
    print('Split the dataset with method v3')

    train = []
    val = []
    trainval = []
    test = []
    mapping = []
    idx = 0

    group_folders = os.listdir(dataset_root)
    group_folders.sort()

    for group_folder in group_folders:
        if 'mixmode' in group_folder:
            continue

        group_path = os.path.join(dataset_root, group_folder)
        frame_folders = os.listdir(group_path)
        frame_folders.sort()

        for i, frame_folder in enumerate(frame_folders):
            mapping_name = f'{idx:06d}'
            mapping.append(f'{mapping_name} {group_folder}/{frame_folder}')

            if i % (rate + 1) <= rate - 1:
                train.append(mapping_name)
            else:
                val.append(mapping_name)
            trainval.append(mapping_name)

            # increment the index
            idx += 1

    print(f'num_train: {len(train)}')
    print(f'num_val: {len(val)}')
    print(f'num_trainval: {len(trainval)}')
    print(f'num_test: {len(test)}')
    print(f'train/val: {len(train) / len(val):.2f}')

    output_root = os.path.join(output_root, 'ImageSets')
    if not os.path.exists(output_root):
        os.makedirs(output_root)

    with open(os.path.join(output_root, 'train.txt'), 'w') as f:
        for item in train:
            f.write(item + '\n')
    print(f'save {os.path.join(output_root, "train.txt")}')

    with open(os.path.join(output_root, 'val.txt'), 'w') as f:
        for item in val:
            f.write(item + '\n')
    print(f'save {os.path.join(output_root, "val.txt")}')

    with open(os.path.join(output_root, 'trainval.txt'), 'w') as f:
        for item in trainval:
            f.write(item + '\n')
    print(f'save {os.path.join(output_root, "trainval.txt")}')

    with open(os.path.join(output_root, 'test.txt'), 'w') as f:
        for item in test:
            f.write(item + '\n')
    print(f'save {os.path.join(output_root, "test.txt")}')

    with open(os.path.join(output_root, 'mapping.txt'), 'w') as f:
        for item in mapping:
            f.write(item + '\n')


if __name__ == '__main__':
    ROOT_FlexRadar_label = '/mnt/ourDataset_v2/ourDataset_v2_label'

    # split_v1(root_dataset=ROOT_FlexRadar_label,
    #          root_output='/mnt/ourDataset_v2')

    # split_v2(dataset_root=ROOT_FlexRadar_label,
    #          output_root='/mnt/HotDisk/personal_data/aify/FlexRadar/lidar')

    split_v3(dataset_root=ROOT_FlexRadar_label,
             output_root='')
