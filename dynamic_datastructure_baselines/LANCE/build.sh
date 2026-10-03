#!/bin/bash

# SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION.
# SPDX-License-Identifier: Apache-2.0

# libcugraph (cuKTrussSim) build script -- trimmed to libcugraph + C++ tests only.

# Abort script on first error
set -e

NUMARGS=$#
ARGS=$*

# NOTE: ensure all dir changes are relative to the location of this
# script, and that this script resides in the repo dir!
REPODIR=$(cd "$(dirname "$0")"; pwd)

# Valid args to this script (all possible targets and options) - only one per line
VALIDARGS="
   clean
   uninstall
   libcugraph
   cpp-mgtests
   all
   -v
   -g
   -n
   --allgpuarch
   --skip_cpp_tests
   --cmake_default_generator
   --clean
   -h
   --help
"

HELP="$0 [<target> ...] [<flag> ...]
 where <target> is:
   clean                      - remove all existing build artifacts and configuration (start over)
   uninstall                  - uninstall libcugraph from a prior build/install (see also -n)
   libcugraph                 - build libcugraph.so and the single-GPU (SG) test binaries
   cpp-mgtests                - also build the multi-GPU (MG) test binaries (adds MPI as a dependency)
   all                        - build libcugraph and all C++ tests (SG + MG)
 and <flag> is:
   -v                         - verbose build mode
   -g                         - build for debug
   -n                         - do not install after a successful build
   --allgpuarch               - build for all supported GPU architectures
   --skip_cpp_tests           - do not build the SG test binaries
   --cmake_default_generator  - use the default cmake generator instead of ninja
   --clean                    - clean an individual target (note: to do a complete rebuild, use the clean target described above)
   -h                         - print this text

 default action (no args) is to build and install 'libcugraph' (with SG tests)

 libcugraph build dir is: \${LIBCUGRAPH_BUILD_DIR}

 Set env var LIBCUGRAPH_BUILD_DIR to override libcugraph build dir.
"
LIBCUGRAPH_BUILD_DIR=${LIBCUGRAPH_BUILD_DIR:=${REPODIR}/cpp/build}

BUILD_DIRS="${LIBCUGRAPH_BUILD_DIR}"

# Set defaults for vars modified by flags to this script
VERBOSE_FLAG=""
CMAKE_VERBOSE_OPTION=()
BUILD_TYPE=Release
INSTALL_TARGET=(--target install)
BUILD_CPP_TESTS=ON
BUILD_CPP_MG_TESTS=OFF
BUILD_ALL_GPU_ARCH=0
CMAKE_GENERATOR_OPTION=(-G Ninja)

# Set defaults for vars that may not have been defined externally
#  FIXME: if PREFIX is not set, check CONDA_PREFIX, but there is no fallback from there!
INSTALL_PREFIX=${PREFIX:=${CONDA_PREFIX}}
PARALLEL_LEVEL=${PARALLEL_LEVEL:=$(nproc)}

function hasArg {
    (( NUMARGS != 0 )) && (echo " ${ARGS} " | grep -q " $1 ")
}

function buildDefault {
    (( NUMARGS == 0 )) || ! (echo " ${ARGS} " | grep -q " [^-][a-zA-Z0-9\_\-]\+ ")
}

if hasArg -h || hasArg --help; then
    echo "${HELP}"
    exit 0
fi

# Check for valid usage
if (( NUMARGS != 0 )); then
    for a in ${ARGS}; do
        if ! (echo "${VALIDARGS}" | grep -q "^[[:blank:]]*${a}$"); then
            echo "Invalid option: ${a}"
            exit 1
        fi
    done
fi

# Process flags
if hasArg -v; then
    VERBOSE_FLAG="-v"
    CMAKE_VERBOSE_OPTION=(--log-level=VERBOSE)
fi
if hasArg -g; then
    BUILD_TYPE=Debug
fi
if hasArg -n; then
    INSTALL_TARGET=()
fi
if hasArg --allgpuarch; then
    BUILD_ALL_GPU_ARCH=1
fi
if hasArg --skip_cpp_tests; then
    BUILD_CPP_TESTS=OFF
fi
if hasArg cpp-mgtests || hasArg all; then
    BUILD_CPP_MG_TESTS=ON
fi
if hasArg --cmake_default_generator; then
    CMAKE_GENERATOR_OPTION=()
fi

# If uninstall target given, run it prior to any other steps
if hasArg uninstall; then
    if [[ "$INSTALL_PREFIX" != "" ]]; then
        rm -rf "${INSTALL_PREFIX}/include/cugraph"
        rm -f  "${INSTALL_PREFIX}/lib/libcugraph.so"
        rm -rf "${INSTALL_PREFIX}/lib/cmake/cugraph"
    fi
    # This may be redundant given the above, but can also be used in case
    # there are other installed files outside of the locations above.
    if [ -e "${LIBCUGRAPH_BUILD_DIR}/install_manifest.txt" ]; then
        xargs rm -f < "${LIBCUGRAPH_BUILD_DIR}/install_manifest.txt" > /dev/null 2>&1
    fi
fi

if hasArg clean; then
    # Ignore errors for clean since missing files, etc. are not failures
    set +e
    # If the dirs to clean are mounted dirs in a container, the contents should
    # be removed but the mounted dirs will remain. find removes all contents but
    # leaves the dirs; rmdir attempts to remove the dirs but can fail safely.
    for bd in ${BUILD_DIRS}; do
        if [ -d "${bd}" ]; then
            find "${bd}" -mindepth 1 -delete
            rmdir "${bd}" || true
        fi
    done
    # Go back to failing on first error for all other operations
    set -e
fi

################################################################################
# Configure, build, and install libcugraph (+ C++ tests)
if buildDefault || hasArg libcugraph || hasArg all; then
    if hasArg --clean; then
        if [ -d "${LIBCUGRAPH_BUILD_DIR}" ]; then
            find "${LIBCUGRAPH_BUILD_DIR}" -mindepth 1 -delete
            rmdir "${LIBCUGRAPH_BUILD_DIR}" || true
        fi
    else
        if (( BUILD_ALL_GPU_ARCH == 0 )); then
            # NOTE 2026-10-02: pinned to sm_120 (Blackwell) so a debug rebuild
            # compiles one architecture instead of the full fatbin. ORIGINAL:
            #   CUGRAPH_CMAKE_CUDA_ARCHITECTURES="NATIVE"
            CUGRAPH_CMAKE_CUDA_ARCHITECTURES="120"
            echo "Building for sm_120 only..."
        else
            CUGRAPH_CMAKE_CUDA_ARCHITECTURES="RAPIDS"
            echo "Building for *ALL* supported GPU architectures..."
        fi
        mkdir -p "${LIBCUGRAPH_BUILD_DIR}"
        cd "${LIBCUGRAPH_BUILD_DIR}"
        cmake -B "${LIBCUGRAPH_BUILD_DIR}" -S "${REPODIR}/cpp" \
              -DCMAKE_INSTALL_PREFIX="${INSTALL_PREFIX}" \
              -DCMAKE_CUDA_ARCHITECTURES=${CUGRAPH_CMAKE_CUDA_ARCHITECTURES} \
              -DCMAKE_BUILD_TYPE=${BUILD_TYPE} \
              -DBUILD_TESTS=${BUILD_CPP_TESTS} \
              -DBUILD_CUGRAPH_MG_TESTS=${BUILD_CPP_MG_TESTS} \
              "${CMAKE_GENERATOR_OPTION[@]}" \
              "${CMAKE_VERBOSE_OPTION[@]}" \
              ${EXTRA_CMAKE_ARGS}

        cmake --build "${LIBCUGRAPH_BUILD_DIR}" "-j${PARALLEL_LEVEL}" "${INSTALL_TARGET[@]}" "${VERBOSE_FLAG}"
    fi
fi
