git submodule update --recursive --init

cd extern/ramulator2
git fetch origin
git checkout ONNXim-Attacc

cd ../..
mkdir -p build && cd build
conan install .. --build=missing
cmake ..
make -j$(nproc)
cd ..