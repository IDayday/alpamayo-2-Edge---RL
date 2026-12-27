"""WorldEngine renderer on a previously indexed asset. Extract only on a cache miss."""
import os,sys,pickle,fcntl,json,ast
from pathlib import Path
import numpy as np
here=Path.cwd();base=here/'factory'
sys.path.insert(0,str(here))
def materialize(k,cache):
    from factory.maps import add_map
    scene=pickle.load((base/'full'/(k+'.pkl')).open('rb'))
    member=next((base/'parts').glob('*/'+k+'.json'))
    row=json.loads(member.read_text())
    record=pickle.loads(member.with_suffix('.video').read_bytes())
    meta=scene['metadata'];log,t=k.rsplit('-',1)
    frames=next(v for v in record.values() if v['log_name']==log)['frame_infos']
    first=next(u for u in frames if not u['skipped'])
    by_token={f['token']:f for f in frames}
    meta.update(digitaltwin_ego2globals=np.stack([u['ego2global'] for u in frames]),asset_frame_count=len(frames),
            asset_log=log,asset_tokens_matched=sum(a in by_token for a in meta['nuplan_lidar_pc_tokens']),
            asset_center_skipped=bool(by_token[t]['skipped']))
    for name,cam in scene['cameras'].items():
        native=first['cams'][name];cal=native.get('colmap_param') or native
        cam.update(intrinsic=np.asarray(cal['cam_intrinsic']),distortion=np.asarray(cal['distortion']))
    for root in [Path(p) for p in os.environ.get('WORLD_CACHES','').split(os.pathsep) if p]+[Path(cache)]:
        if (root/k/'background'/(k+'.ckpt')).exists():return add_map(scene),root
    part=member.parent;folder=Path(cache)/k/'background'
    folder.mkdir(parents=True,exist_ok=True);dest=folder/(k+'.ckpt')
    with (folder/'write.lock').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        if not dest.exists():
            src=part/(k+'.ckpt')
            if src.exists():dest.symlink_to(src.resolve())
            else:
                sys.path.insert(0,str(base/'deps'));import indexed_gzip
                data=json.loads((part/'inventory.json').read_text())
                with indexed_gzip.IndexedGzipFile(data['archive'],index_file=str(part/'archive.gzidx')) as z:
                    z.seek(row['offset']);need=row['size']
                    tmp=dest.with_suffix('.part')
                    with tmp.open('wb') as out:
                        while need:
                            block=z.read(min(4<<20,need))
                            if not block:raise EOFError('asset transfer')
                            out.write(block);need-=len(block)
                    tmp.replace(dest)
    return add_map(scene),Path(cache)
script=here/'render.py'
src=script.read_text().replace('from factory.load import materialize','')
exec(compile(src,str(script),'exec'),dict(__file__=str(script),__name__='__main__',materialize=materialize))
