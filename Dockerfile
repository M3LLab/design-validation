# Reproducible environment for the pixel-level cloak validation, with a 64-bit,
# MUMPS-enabled PETSc so the config's `solver: petsc` routes LU -> MUMPS and the
# assembled matrix can exceed 2**31 nonzeros.
#
# This image used to pull PETSc as a conda-forge binary. It can't any more:
# conda-forge publishes only real/complex/cuda variants of `petsc`, all built with
# 32-bit PetscInt — there is no 64-bit-index build to install. So PETSc is compiled
# from source here, the same way install.sh does it on bare metal, and the two
# environments now match. Cost: the petsc layer takes ~20-40 min to build once.
#
# Build:  docker build -t cloak-val .
# Test :  docker run --rm cloak-val                 # runs docker_test.sh
# Check:  docker run --rm cloak-val python check_petsc64.py
# Sweep:  docker run --rm -e START=3 -e STEP=1 -e MAX=4 cloak-val \
#             bash sweep_to_oom_solid.sh
#   (3 e/px = the default START=130 needs ~360 GB — override START for small boxes.)
FROM python:3.12-slim-bookworm

# Build toolchain for the PETSc source build (C/C++/Fortran + MPI + 32-bit-int
# BLAS; flex+bison for ptscotch), plus the runtime libs the gmsh wheel and OpenMP
# need and gawk for the sweep's predictor. CMake is NOT taken from apt — see below.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential gfortran \
        libopenmpi-dev openmpi-bin \
        libopenblas-dev \
        flex bison \
        libgl1 libglu1-mesa libxrender1 libxcursor1 libxft2 libxinerama1 \
        libgomp1 gawk ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# 64-bit PETSc. --with-64-bit-indices makes PetscInt int64 so the CSR handed to
# PETSc.Mat().createAIJ() in vendor/jax_fem/solver.py survives .astype(PETSc.IntType)
# past 2**31 nonzeros. Deliberately NOT --with-64-bit-blas-indices: PETSc's MUMPS
# package raises "MUMPS cannot be used with with-64-bit-blas-indices", so BLAS keeps
# 32-bit ints (libopenblas-dev above is the right one). --download-mumps builds MUMPS
# in selective-64-bit mode, valid against either PETSc index size.
# CMake for PETSc's metis/parmetis packages. Three constraints, all learned the hard
# way, which is why this is a standalone Kitware binary and not apt or pip:
#   * >= 3.26 — bookworm's 3.25.1 fails with "A package requires CMake version 3.26.0".
#   * <  4    — CMake 4 dropped the pre-3.5 cmake_minimum_required METIS still declares.
#   * a real binary, not the pip `cmake` wheel — that ships a Python console script,
#     and PETSc's configure does not pick it up when run under `pip install petsc`
#     ("CMake not found, needed to build METIS"), even though it works from a shell.
ARG CMAKE_VERSION=3.31.10
RUN arch="$(uname -m)" && \
    python -c "import sys,urllib.request;urllib.request.urlretrieve(sys.argv[1],'/tmp/cmake.tgz')" \
        "https://github.com/Kitware/CMake/releases/download/v${CMAKE_VERSION}/cmake-${CMAKE_VERSION}-linux-${arch}.tar.gz" && \
    mkdir -p /opt/cmake && tar xzf /tmp/cmake.tgz -C /opt/cmake --strip-components=1 && \
    rm /tmp/cmake.tgz
ENV PATH=/opt/cmake/bin:$PATH

ENV PETSC_CONFIGURE_OPTIONS="--with-64-bit-indices --download-mumps --download-scalapack --download-metis --download-parmetis --download-ptscotch --with-debugging=0"
RUN cmake --version && \
    pip install --no-cache-dir petsc && \
    pip install --no-cache-dir petsc4py

# Everything else ships as a wheel — no compiler involved.
RUN pip install --no-cache-dir \
        jax numpy scipy matplotlib \
        "gmsh>=4.12" "meshio>=5.3" "fenics-basix>=0.9" \
        h5py "pydantic>=2.5" pyyaml pyfiglet

WORKDIR /app
COPY . /app

# Headless gmsh + matplotlib, no HDF5 file locking, modest OpenMP fan-out.
ENV MPLBACKEND=Agg \
    LIBGL_ALWAYS_SOFTWARE=1 \
    HDF5_USE_FILE_LOCKING=FALSE \
    OMP_NUM_THREADS=4

RUN chmod +x sweep_to_oom_solid.sh sweep_to_oom.sh docker_test.sh 2>/dev/null || true

# Fail the build loudly if PETSc came out 32-bit or without MUMPS, rather than
# letting a sweep discover it hours in.
RUN python check_petsc64.py

# Default: prove the new mesh works and sweep_to_oom_solid.sh runs at small rf.
CMD ["bash", "docker_test.sh"]
