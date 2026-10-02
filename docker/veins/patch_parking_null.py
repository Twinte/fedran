"""Patch Veins 5.3.1 TraCIScenarioManager: skip parking events of vehicles that
have no managed module (unequipped / filtered vTypes).

Upstream 5.3.1 guards arrival and teleport events with `if (mod)`, but the
VAR_PARKING_STARTING/ENDING_VEHICLES_IDS branches dereference the module
unconditionally, which segfaults when a non-instantiated vehicle parks (seen
with MoST, moduleType "...*=0"). This adds the same guard to both branches.
"""
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else
            "/opt/veins/src/veins/modules/mobility/traci/TraCIScenarioManager.cc")
source = path.read_text()
needle = ("cModule* mod = getManagedModule(idstring);\n"
          "                auto mobilityModules = getSubmodulesOfType<TraCIMobility>(mod);")
patched = ("cModule* mod = getManagedModule(idstring);\n"
           "                if (!mod) continue; // fedran patch: unmanaged (filtered) vehicle\n"
           "                auto mobilityModules = getSubmodulesOfType<TraCIMobility>(mod);")
count = source.count(needle)
if count != 2:
    raise SystemExit(f"expected 2 unguarded parking branches, found {count}")
path.write_text(source.replace(needle, patched))
print("patched parking branches:", count)
