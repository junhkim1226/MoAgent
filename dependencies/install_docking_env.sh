mamba create -n docking_env python=3.10 -y
source $MAMBA_ROOT_PREFIX/etc/profile.d/mamba.sh
mamba activate docking_env
which python3
sleep 1

# conformer generation with ETflow
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install pyg_lib torch_cluster -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
pip install etflow

# docking with unimol-dock2
pip install rdkit-pypi==2022.9.3 -i https://pypi.tuna.tsinghua.edu.cn/simple/ --trusted-host pypi.tuna.tsinghua.edu.cn
pip install biopandas tqdm scikit-learn biopython
pip install git+https://github.com/dptech-corp/Uni-Core.git
