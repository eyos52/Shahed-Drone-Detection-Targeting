#!/bin/bash
# Run inside the container from /home/root
cd /home/root
export SOC=am69a
export TIDL_TOOLS_PATH=${TIDL_TOOLS_PATH:-/home/root/tools/AM69A/tidl_tools}
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$TIDL_TOOLS_PATH:/home/root/tools/osrt_deps:/home/root/tools/osrt_deps/opencv_4.2.0_x86_u22/opencv/
mkdir -p out
script -q -e -c "python3 compileOrt.py" out/compileOrt.log
echo "exit code: $?"
ls -la out/shahed_edge_fall26/artifacts
