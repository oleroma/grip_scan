#!/usr/bin/env bash
# Rebuild the whole grip rig (rig, scan pose, trigger controls, handles, mock-up) on a fresh Grip.blend.
# Run it whenever the Grip repo moves on. The grip shape comes from an existing solve, so nothing is re-solved.
#
#   rig_handles/rebuild_on_grip.sh GRIP_BLEND SOLVE_JSON OUT_DIR
#
# Needs: python with bpy matching the Blender that saved Grip.blend (pip install bpy==5.3.1 numpy scipy pillow),
#        the Grip repo checked out next to grip_scan (for its add-ons), the hand hold .blend and exception zone
#        (defaults in grip_rig/build_grip_rig.py and grip_rig/rig_core.py).
# OUT_DIR holds the scanned hand: keep it out of this public repo (use build/gen/ or the project files).
set -euo pipefail
GRIP=${1:?Grip.blend}; SOLVE=${2:?solve json}; OUT=${3:?output folder}
PY=${PY:-python}
HERE=$(cd "$(dirname "$0")/.." && pwd)
W="$OUT/work"; mkdir -p "$W" "$OUT/stl"
"$PY" "$HERE/grip_rig/build_grip_rig.py" -- --grip "$GRIP" --out "$W/grip_rig.blend" --work "$W"
"$PY" "$HERE/grip_rig/extract_hand.py" -- --work "$W"
"$PY" "$HERE/grip_rig/export_bones.py" -- --rig "$W/grip_rig.blend" --work "$W"
"$PY" "$HERE/grip_rig/pose_in_blender.py" -- --rig "$W/grip_rig.blend" --work "$W" --solve "$SOLVE" --out "$W/posed.blend"
"$PY" "$HERE/trigger_controls/build_trigger_controls.py" "$W/posed.blend" "$W/combined.blend"
"$PY" "$HERE/rig_handles/add_rig_handles.py" "$W/combined.blend" "$OUT/grip_rig_handles.blend" --stl-dir "$OUT/stl"
echo "done: $OUT/grip_rig_handles.blend"
