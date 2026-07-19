#!/bin/bash

PYBIND11_CMAKE_DIR=$(python -c "import pybind11; print(pybind11.get_cmake_dir())")

mkdir -p build
cd build
cmake -DCMAKE_PREFIX_PATH="${PYBIND11_CMAKE_DIR}" ../AI/cpp
cmake --build .
mv reversi_bitboard_cpp.* ../AI/cpp/
mv reversi_mcts_cpp.* ../AI/cpp/
cd ..
rm -rf build
echo "C++ module built and moved to AI/cpp successfully!"
