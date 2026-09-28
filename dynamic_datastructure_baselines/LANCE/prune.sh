#!/bin/bash
# Reduce the vendored cuGraph tree to just what single-GPU graph creation needs.
set -e

ROOT=/raid/jnke/time-series/dynamic_graphs/datastrcture_blueprint/cpp

cd "${ROOT}/src"

# Algorithm modules: graph creation needs none of them.
for d in community centrality traversal link_analysis link_prediction sampling \
         components layout generators c_api mtmg tree linear_assignment cores \
         lookup from_cugraph_ops; do
  rm -rf "$d"
done

# structure/: keep only the SG graph-creation translation units.
KEEP="create_graph_from_edgelist_impl.cuh
create_graph_from_edgelist_sg_v32_e32.cu
create_graph_from_edgelist_sg_v32_e64.cu
create_graph_from_edgelist_sg_v64_e64.cu
renumber_edgelist_impl.cuh
renumber_edgelist_sg_v32_e32.cu
renumber_edgelist_sg_v32_e64.cu
renumber_edgelist_sg_v64_e64.cu
renumber_utils_impl.cuh
renumber_utils_sg_v32_e32.cu
renumber_utils_sg_v32_e64.cu
renumber_utils_sg_v64_e64.cu
graph_impl.cuh
graph_sg_v32_e32.cu
graph_sg_v32_e64.cu
graph_sg_v64_e64.cu
graph_view_impl.cuh
graph_view_sg_v32_e32.cu
graph_view_sg_v32_e64.cu
graph_view_sg_v64_e64.cu"

cd structure
STAGE=$(mktemp -d)
for f in ${KEEP}; do
  if [ -f "$f" ]; then mv "$f" "${STAGE}/"; fi
done
rm -f ./*.cu ./*.cuh ./*.hpp
mv "${STAGE}"/* .
rmdir "${STAGE}"

# The vendored test suite indexes every algorithm; drop it.
rm -rf "${ROOT}/tests"

echo "=== src/"
ls "${ROOT}/src"
echo "=== src/structure/"
ls "${ROOT}/src/structure"
