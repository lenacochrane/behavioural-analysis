#!/bin/bash
# Run once at the start of a Claude session, after staging this folder into the cloud workspace.
# The scripts expect to live at /home/claude/oct13 (v1) and /home/claude/rt/code (v2).
#   sh setup.sh <path to this claude-tracking folder in the workspace>
set -e
SRC=${1:-$(dirname "$0")}
mkdir -p /home/claude/oct13 /home/claude/rt/code
cp "$SRC"/pipeline_v1/* /home/claude/oct13/
cp "$SRC"/pipeline_v2/*.py "$SRC"/pipeline_v2/*.sh /home/claude/rt/code/
cp "$SRC"/pipeline_v2/decode.py /home/claude/rt/
pip install --quiet --break-system-packages sleap-io opencv-python-headless scikit-image scipy 2>/dev/null || true
python3 -c "import sleap_io, cv2, skimage, scipy; print('setup ok: sleap-io', sleap_io.__version__)"
