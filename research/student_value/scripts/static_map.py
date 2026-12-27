"""Read-only lane geometry. No use of logged future traffic, routes, outcomes, or teacher actions."""
import sys,os,numpy as np
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,os.environ['NAVSAFE_ROOT'])
from navsafe.env.loaders.py123d import Py123DLoader
def sample(token):
    src=Path(os.environ['NAVSAFE_DATA_ROOT'])/'full_test'/token/'arrow'
    # Frame 0 defines the same origin as in the simulated demonstration.
    sd=Py123DLoader().load(SimpleNamespace(py123d_data_root=str(src),py123d_frame_window=(0,3),
                           start_scenario_index=0,remove_agents=True))
    lanes=[]
    for row in sd['map_features'].values():
        if 'lane_group_id' not in row or 'polyline' not in row:continue
        points=np.asarray(row['polyline'])[:,:2]
        delta=np.diff(points,axis=0)
        length=np.linalg.norm(delta,axis=1);ix=length>1.e-4
        if ix.any():
            lanes.append(np.column_stack((points[:-1][ix],delta[ix]/length[ix,None],length[ix],
                 np.full(ix.sum(),float(row.get('is_intersection',False))))))
    return np.concatenate(lanes) if lanes else np.empty((0,6))
if __name__=='__main__':np.save(sys.argv[2],sample(sys.argv[1]))
