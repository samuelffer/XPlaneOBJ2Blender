#!/bin/bash
# Run the 0.12.0 roundtrip suite (manual + auto) and summarize PASS/FAIL.
# 0.12.0: the 40 files from 0.11.0 + the 16 new 0.12.0 synthetic
# fixtures T1-T16 (texture_map_conflict.obj is a 17th file, run with
# the same harness) x 2 modes, plus the particle negative control.
# lines_patch_off.obj runs with XP_RT_PATCH_OFF=1 (the degradation
# case: unpatched 4.5.0 behaviour).
B=~/workspace/xplane-review/blender/blender-4.1.1-linux-x64/blender
XP2B=~/workspace/xplane-0.7/xp2b
WORK=~/workspace/xplane-0.12/work12
M=~/workspace/xplane-0.9/models
PROJ9=~/workspace/xplane-0.9/proj
B747=~/workspace/xplane-0.10/aircraft/Boeing-B747-400/objects/747_cockpit
MD80OBJ=~/workspace/xplane-0.8.1/aircraft/"McDonnell Douglas MD-80"/objects
FILES=(
  "$M/SF-50/gear.obj"
  "$M/SF-50/fuse.obj"
  "$M/SF-50/wing.obj"
  "$M/Cessna-172SP/cockpit_panel.obj"
  "$M/Cessna-172SP/cockpit_1.obj"
  "$M/Cessna-172SP/cockpit_panel_G1000.obj"
  "$M/Cessna-172SP/gear.obj"
  "$M/Cessna-172SP/lights.obj"
  "$M/Cessna-172SP/instruments_airspeed_ga_tas.obj"
  "$M/Baron-B58/B58_cabin.obj"
  "$M/Baron-B58/B58_panelback.obj"
  "$M/KingAir-C90B/C90B_cockpit2.obj"
  "$M/KingAir-C90B/C90B_CTL32.obj"
  "$PROJ9/aircraft/KingAir C90B/C90B_cockpit.obj"
  "$B747/Cockpit_OH1.obj"
  "$B747/Cockpit_Pedestal1.obj"
  "$WORK/test/synthetic/manip.obj"
  "$WORK/test/synthetic/vlight.obj"
  "$WORK/test/synthetic/custom_lights.obj"
  "$WORK/test/synthetic/detent.obj"
  "$WORK/test/synthetic/magnet.obj"
  "$PROJ9/aircraft/Boeing B737-800/objects/particles/particles.obj"
  "$PROJ9/aircraft/KingAir C90B/objects/particles/particles.obj"
  "$WORK/test/synthetic/attr_hard.obj"
  "$WORK/test/synthetic/attr_poly_os.obj"
  "$WORK/test/synthetic/attr_shadow.obj"
  "$WORK/test/synthetic/attr_shadow_all.obj"
  "$WORK/test/synthetic/attr_draped.obj"
  "$WORK/test/synthetic/attr_layer_group.obj"
  "$WORK/test/synthetic/attr_tilted.obj"
  "$WORK/test/synthetic/attr_regions.obj"
  "$WORK/test/synthetic/attr_solid_camera.obj"
  "$WORK/test/synthetic/attr_shade.obj"
  "$WORK/test/synthetic/attr_light_levels.obj"
  "$WORK/test/synthetic/a13_param_light.obj"
  "$WORK/test/synthetic/a13_named_light.obj"
  "$WORK/test/synthetic/a13_keyed_light.obj"
  "$WORK/test/synthetic/a13_static_light.obj"
  "$MD80OBJ/lights.obj"
  "$B747/Cockpit_Lights.obj"
  # 0.12.0 fixtures T1-T16 (+ the T12b conflict fixture).
  "$WORK/test/synthetic/lod_selective.obj"
  "$WORK/test/synthetic/lod_additive.obj"
  "$WORK/test/synthetic/lod_five.obj"
  "$WORK/test/synthetic/lines.obj"
  "$WORK/test/synthetic/lines_patch_off.obj"
  "$WORK/test/synthetic/landing_gear.obj"
  "$WORK/test/synthetic/decal.obj"
  "$WORK/test/synthetic/hud_glass.obj"
  "$WORK/test/synthetic/rain.obj"
  "$WORK/test/synthetic/rain_patch.obj"
  "$WORK/test/synthetic/luminance.obj"
  "$WORK/test/synthetic/texture_map.obj"
  "$WORK/test/synthetic/texture_map_conflict.obj"
  "$WORK/test/synthetic/manip_device.obj"
  "$WORK/test/synthetic/load_center.obj"
  "$WORK/test/synthetic/scenario_particles.obj"
  "$WORK/test/synthetic/slope_tint.obj"
)
LOG=${1:-/tmp/rt_012.log}
: > "$LOG"
pass=0; fail=0
for mode in manual auto; do
  for f in "${FILES[@]}"; do
    name="$(basename "$f")"
    if [ "$mode" = auto ]; then export XP_RT_AUTO=1; else unset XP_RT_AUTO; fi
    if [ "$name" = "lines_patch_off.obj" ]; then export XP_RT_PATCH_OFF=1; else unset XP_RT_PATCH_OFF; fi
    out=$("$B" -b --factory-startup -noaudio --python "$WORK/tests/test_roundtrip.py" -- "$XP2B" "$f" 2>&1)
    if echo "$out" | grep -q "^PASS$"; then
      echo "PASS [$mode] $name" | tee -a "$LOG"
      pass=$((pass+1))
    else
      echo "FAIL [$mode] $name" | tee -a "$LOG"
      echo "$out" | tail -25 >> "$LOG"
      fail=$((fail+1))
    fi
  done
done
echo "ROUNDTRIP: $pass passed, $fail failed (log $LOG)"
# 0.10.0: particle negative control (PARTICLE-DESIGN §6.4.6) — a
# particles.obj without PARTICLE_SYSTEM falls back to markers and the
# export contains no EMITTER lines.
out=$("$B" -b --factory-startup -noaudio --python "$WORK/tests/test_particles_negative.py" -- "$XP2B" 2>&1)
if echo "$out" | grep -q "^PASS$"; then
  echo "PASS [negative] particles_no_pss" | tee -a "$LOG"
else
  echo "FAIL [negative] particles_no_pss" | tee -a "$LOG"
  echo "$out" | tail -25 >> "$LOG"
fi
