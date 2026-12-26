"""One fixed original-cache readout per endpoint; no aggregation across rows."""
from cache import *
head=sys.argv[1];authorize();d=O/'fixed'/head
with claim(d):
    if complete(d):raise SystemExit(0)
    j=dict(head=head,stage='Fixed')
    if blocked(head):mark(d,j,'fixed','blocked',0,0);raise SystemExit(0)
    mark(d,j,'fixed','running',0,1)
    h=expert().eval();h.load_state_dict(state(head))
    panel=js(O/'inputs/fixed.json');dim=js(O/'inputs/fixed_meta.json')['padding']
    indices=torch.tensor([0,2,5,7],device='cuda')
    for begin in range(0,len(panel),4):
        guard(d);path=d/f'{begin:05d}.jsonl'
        if path.exists():continue
        group=panel[begin:begin+4];data=bank([x['sample'] for x in group],dim)
        with torch.inference_mode():
            values=details(data,*splitloss(h,data,indices))
        with path.with_suffix('.part').open('w') as f:
            for i,(row,value) in enumerate(zip(group,values)):
                print(json.dumps(dict(head=head,task=begin+i,step=int(spec(head)['step']),indices=[0,2,5,7],source='original A native training cache',**row['meta'],**value),allow_nan=False),file=f)
        path.with_suffix('.part').replace(path)
        del data
    mark(d,j,'fixed','done',len(panel),1)
