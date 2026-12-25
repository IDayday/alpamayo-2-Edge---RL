"""Append the archive operation's recovery journal after the exclusive export closes."""
from jobs import *
dest=CODE.parent
records=read(dest/'status.csv')
if (O/'export_errors.json').exists():records.extend(js(O/'export_errors.json'))
records.append(dict(stage='export',job='archive',mode='archive',state='done',source='private run journals',end=time.time(),devices=0))
savecsv(dest/'status.csv',records)
