mamba create -n scoring_env python=3.10 -y
source $MAMBA_ROOT_PREFIX/etc/profile.d/mamba.sh
mamba activate scoring_env
which python3
sleep 1

# scoring with pignet2
pip install pandas scipy requests biopython omegaconf hydra-core tensorboard rdkit dimorphite-dl
pip install torch==1.13.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
pip install pymol-open-source-whl
pip install torch-scatter==2.1.0 torch-sparse==0.6.17 torch-cluster==1.6.0 -f https://data.pyg.org/whl/torch-1.13.1+cu117.html
pip install "numpy<2"
pip install "torch-geometric>=2.0.0"
