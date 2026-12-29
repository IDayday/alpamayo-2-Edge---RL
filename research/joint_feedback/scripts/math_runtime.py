"""Import selected original numerical definitions without historical launch or audit code."""
from common import *
import ast,math,copy,random,datetime
import numpy as np,torch
import torch.nn.functional as F
import torch.distributed as dist
DEPTH=5
A0,A1,K0,K1=torch.tensor([.02902694707164455,.6810426736454882,.0002692167976330542,.026148280660833106],dtype=torch.bfloat16).float().tolist()
def definitions(file,names):
 tree=ast.parse((Y/file).read_text());tree.body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))and n.name in names]
 exec(compile(tree,file,'exec'),globals())
definitions('response.py',{'integrate','state'})
definitions('tracker.py',{'wrap','lqr','ctrl_residual'})
definitions('tail.py',{'assemble','Past','velocities','packed','Master'})
definitions('learn.py',{'rate','loss_fn','denoising_ids','step_loss'})
definitions('commands.py',{'coeff','weights','jactrl'})

def feature(name):
 for root in (WORK/'features',G/'features',Y/'features'):
  p=root/(name+'.pt')
  if p.exists():return torch.load(p,map_location='cpu',mmap=True,weights_only=True)
 raise FileNotFoundError('required observation feature missing')
