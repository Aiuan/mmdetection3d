conda create -n virpoint python=3.9 -y
conda activate virpoint

conda install pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 pytorch-cuda=11.7 -c pytorch -c nvidia

pip install -U openmim
mim install 'mmengine==0.10.5'
mim install 'mmcv==2.0.0'
mim install 'mmdetection==3.0.0'
mim install 'mmdetection3d==1.4.0'

pip intall cumm-cu117==0.4.11
pip install spconv-cu117==2.3.6
pip install numpy==1.23.0
