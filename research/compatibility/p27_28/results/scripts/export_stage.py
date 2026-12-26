"""Archive one completed stage without changing any experimental worker."""
from export import *
stage=sys.argv[1];start=time.time()
with claim(O/('export_'+stage)):
    shutil.copytree(O/'plan',dest/'plan',dirs_exist_ok=True)
    if stage in ('Prefix','Fit'):
        measurements(stage)
    elif stage=='Probe':
        (dest/'Probe').mkdir(exist_ok=True)
        with Jsonl(dest/'Probe','samples') as log:
            for i,j in enumerate(rows('probe')):
                d=O/'probe/rows'/str(i)
                log.write(clean(dict(task=i,**js(d/'result.json'))))
                statuses.append(dict(js(d/'status.json'),task=i))
        with Jsonl(dest/'plan','alternate_paths') as log:
            for j in rows('panel'):
                for item in js(O/'cache_inputs'/(j['branch']+'.json')):
                    log.write(clean(js(alternate_path(item['name']).with_suffix('.json'))))
    elif stage in {j['stage'] for j in rows('episodes')}:
        closed(stage)
    else:raise ValueError(stage)
    savecsv(dest/stage/'status.csv',clean(statuses))
    record=dict(stage=stage,start=start,end=time.time(),state='exported',command='run.sh export-stage '+stage)
    write(O/('exported_'+stage+'.json'),record)
    with (O/'archive_commands.jsonl').open('a') as f:print(json.dumps(record),file=f)
    print('stage_raw_export_complete',stage,flush=True)
