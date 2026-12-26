"""Reuse exact prior training Capture material; never collect or use evaluation inputs."""
from jobs import *
import shutil

for s in rows('sources'):
    d=O/'sources'/s['id'];d.mkdir(exist_ok=True)
    with claim(d):
        if (d/'source.json').exists():continue
        try:
            records=[]
            try:
                old=js(OLD2324/'sources'/s['id']/'source.json')
                oldrows=js(OLD2324/'sources'/s['id']/'rows.json')
                for f in map(int,s['extra_frames'].split()):
                    key='live_'+s['id']+'@'+str(f)
                    row=js(OLD2324/'live'/(key+'.json'))
                    write(O/'live'/(key+'.json'),row)
                    path=O/'live'/(row['name']+'.pt');path.parent.mkdir(exist_ok=True)
                    if not path.exists():path.symlink_to(OLD2324/'live'/(row['name']+'.pt'))
                    records.append(next(r for r in oldrows if int(r['frame'])==f))
                write(d/'rows.json',records)
                write(d/'source.json',dict(s,state='ready',origin='OLD2324 pre-extracted training Capture',provider_run=spec(s['source_head'])['run'],time=time.time()))
            except FileNotFoundError:
                raise
            print('source_reused',s['id'],flush=True)
        except FileNotFoundError:
            # The original extractor acquires its own source lease after this scope.
            (d/'recover_from_original').write_text(s['source_job'])
        except Exception as exc:
            write(d/'source.json',dict(s,state='blocked',reason=type(exc).__name__+': '+str(exc),time=time.time()))
            print('source_blocked',s['id'],type(exc).__name__,str(exc),flush=True)

for s in rows('sources'):
    d=O/'sources'/s['id']
    if (d/'recover_from_original').exists() and not (d/'source.json').exists():
        from capture_source import build
        build(s)
