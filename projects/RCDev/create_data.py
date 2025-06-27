import argparse

from data_converters import vod_converter as vod
from data_converters import vod_depth_converter as vod_depth
from data_converters import vod_mm_converter as vod_mm

parser = argparse.ArgumentParser(description='Data converter arg parser')
parser.add_argument('dataset', default='vod', help='name of the dataset')
parser.add_argument('--root-path', type=str, help='specify the root path of dataset')
parser.add_argument('--only-summary', action='store_true', help='only do summary about dataset')
args = parser.parse_args()


def vod_data_prep(root_path, info_prefix='vod', summary_only=False):
    if summary_only:
        vod.summary_dataset(root_path, info_prefix)
        return

    vod.create_plane(root_path)

    vod.create_reduced_point_cloud(root_path)

    vod.create_vod_info_file(root_path, info_prefix)

    vod.create_groundtruth_database(root_path, info_prefix, info_path=f'{info_prefix}_infos_train.pkl')


def vod_depth_data_prep(root_path, info_prefix='vod_depth', summary_only=False):
    if summary_only:
        vod_depth.summary_dataset(root_path, info_prefix)
        return

    vod_depth.create_depth(root_path)

    vod_depth.create_gt_depth(root_path)

    vod_depth.create_vod_depth_info_file(root_path, info_prefix)

def vod_mm_data_prep(root_path, info_prefix='vod_mm', summary_only=False):
    if summary_only:
        return

    vod_mm.create_plane(root_path)

    vod_mm.create_mm_point_cloud(root_path, depth_folder='depth_penet')


def main():
    if args.dataset == 'vod':
        vod_data_prep(root_path=args.root_path, summary_only=args.only_summary)
    elif args.dataset == 'vod_depth':
        vod_depth_data_prep(root_path=args.root_path, summary_only=args.only_summary)
    elif args.dataset == 'vod_mm':
        vod_mm_data_prep(root_path=args.root_path, summary_only=args.only_summary)
    else:
        raise NotImplementedError(f'Don\'t support {args.dataset} dataset.')


if __name__ == '__main__':
    main()
