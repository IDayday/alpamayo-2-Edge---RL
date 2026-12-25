"""Read existing root tracking probes, without loading autonomous results."""
from jobs import *
import gzip
wanted={'c267-1','c152-14','c031-6','c051-0','c152-12','c133-2','c004-6','c012-3','c080-4','c080-8'}
data={}
paths=[R/'research/compatibility/p13_14/results/P14a/dense.jsonl.gz']
paths+=sorted((R/'research/compatibility/p15_16/results/P16b').glob('dense-*.jsonl.gz'))
for path in paths:
    with gzip.open(path,'rt') as f:
        for line in f:
            row=json.loads(line)
            if row['head']=='root' and row['role']=='repair' and row['branch'] in wanted:
                key=row['branch'],int(row['frame']),int(row['phase'])
                data.setdefault(key,dict(branch=key[0],frame=key[1],phase=key[2],C=row['C'],prob=row['prob'],origin=str(path.relative_to(R))))
write(O/'root_probes.json',list(data.values()))
