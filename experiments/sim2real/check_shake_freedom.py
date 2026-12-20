"""Compare fixed versus unspecified shake axes at identical synthetic Z1 table poses."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np

from board_physics import LAYOUT
from lab_layout import board_corners
from program_playback import preflight
from task_program import validate_tree


CONFIG = json.loads(LAYOUT.read_text())
Q = np.array([0,1.45,-1.1,-.35,0,0,-.4])


def trial(spec):
    kind,x,y,yaw = spec
    size = CONFIG["object_sizes_m"][kind]
    name = "cube-1" if kind == "yellow_cube" else "parcel-1"
    obj = dict(id=name,candidate=kind,qwen_crop=kind,semantic_match=True,size_m=size,
               center_m=[x,y,CONFIG["operation_surface_z_m"]+size[2]/2],yaw_deg=yaw)
    ctx = dict(mode="mujoco_simulated_feedback",scene_estimate=dict(status="observed",objects=[obj]))
    results = {}
    for a in ("y","x","z","auto"):
        p = validate_tree([["pick",name],["shake",a,2]],[obj])
        try:
            d = preflight(p,ctx,Q,LAYOUT)
            m = d["metrics"][-1]
            assert (a == "auto" or m["axis"] == a) and len(m["cycle_spans_mm"]) == 2
            results[a] = dict(passed=True, wrist=d["wrist"], metrics=m)
        except ValueError as exc:
            results[a] = dict(passed=False,reason=str(exc))
    assert results["auto"]["passed"] == any(results[a]["passed"] for a in "xyz")
    return dict(object=obj,results=results)


if __name__ == "__main__":
    corners = board_corners(CONFIG)
    low,high = corners.min(0)+.07,corners.max(0)-.07
    grid = product(CONFIG["object_sizes_m"], np.linspace(low[0],high[0],5,dtype=float).tolist(),
                   np.linspace(low[1],high[1],4,dtype=float).tolist(),(0,22.5,45))
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for item in pool.map(trial,grid):
            rows.append(item)
            if len(rows)%20 == 0:
                print(len(rows), {a:sum(r["results"][a]["passed"] for r in rows)
                                  for a in ("y","x","z","auto")},flush=True)
                (Path(__file__).parent/"logs/board-shake-axes.json").write_text(
                    json.dumps(rows,ensure_ascii=False,indent=2)+"\n")
