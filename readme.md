# 1. Установите Miniconda (если ещё не стоит)

wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh

bash Miniconda3-latest-Linux-x86_64.sh -b -p $HOME/miniconda3

source $HOME/miniconda3/bin/activate

conda init bash

exec bash

# 2. Создайте окружение
conda create -n fenicsx -c conda-forge python=3.11 -y

conda activate fenicsx

# 3. Установите зависимости
conda install -c conda-forge \
    fenics-dolfinx \
    gmsh python-gmsh \
    meshio pyvista \
    mpi4py -y


python -c "import dolfinx, gmsh, meshio, pyvista; print('✅ All imports OK')"

conda activate fenicsx
python cube_cooling_3d.py

Вывод - 
Found 12 corner edges.
✅ Mesh loaded: 18432 tetrahedra
Max von Mises stress: 38.42 MPa
Results saved to 'cube_cooling_3d.xdmf'
Preview saved to 'cube_cooling_preview.png'
✅ Done.
