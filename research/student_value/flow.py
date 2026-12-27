"""Small, local decision ledger. Does not submit jobs or inspect models/files."""
import argparse
import json
from pathlib import Path
import fcntl
import os
from datetime import datetime, timezone

# done = completed prerequisite, unavailable = observed missing prerequisite.
# Decisions (S1..S6) use research outcomes, not runner exit codes.
TASKS = {}
def node(key, deps, purpose):
    TASKS[key] = (deps.split(), purpose)

node("BANK", "", "定位父头、修复库、采样与保留配置，登记可用输入")
node("ENGINE", "", "适配训练、分析、断点、独立重置与导出，不启动实验")
node("SPLIT", "", "固定角色、校准来源、独立确认优先级和预算，不读测试成绩")
node("PROBE", "BANK ENGINE SPLIT", "复用或采集训练侧校准回合，生成候选和保留特征")
node("SCORES", "PROBE", "计算冻结分数、稳定性、重合与匹配可行性")
node("S1", "SCORES", "锁定可用基线 BASE 与简单对照，登记退化方法")
node("STUDENTS", "S1", "准备两名学生的独立缓存和共同菜单，禁训")
node("FACTORS", "S1", "按固定优先级准备机制量和干预配对，禁训")
node("L2", "S1", "提交 S2 的方法、置换、预测、配对顺序、完整队列")
node("E2", "L2", "执行 S2，原始结果及配对估计入库")
node("S2", "E2", "裁决选择相对随机、N 和回填的增量")
node("L3", "S2", "冻结仅有的改进与同批参照，禁用 S2 后事后调参")
node("E3", "L3", "运行改进和参考头，计算全部预定差")
node("S3", "E3", "裁决增量并锁定 W、对照与是否准许最终确认")
node("L4", "S3 STUDENTS", "冻结双学生交叉和各自 N")
node("E4", "L4", "执行交叉，计算双向优势与交互")
node("S4", "E4", "裁决学生特异性")
node("L5", "S3 FACTORS", "冻结一种机制与正反条件")
node("E5", "L5", "执行配对干预及操纵检验")
node("S5", "E5", "裁决指定机制，不滚动更换解释")
node("GUIDE", "S3", "有合格 W 时并行回放训练侧有限查询，不接触测试或训练新头")
node("L6", "S3 S4 S5 SPLIT GUIDE", "封存最终规则、公开比较和一次性评测计划")
node("E6", "L6", "只训练事前指定终点，禁读最终结果")
node("TEST", "E6", "冻结所有头后同批一次性外评，全部完成后揭盲")
node("S6", "TEST", "裁决独立确认、历史外域复核或未决")
node("FINAL", "S6", "提交综合证据、结论边界、终止原因和复用索引")

def skipped(key, ledger):
    def state(x):
        return ledger.get(x, {}).get('outcome')
    if key == "FINAL":
        return None
    if any(state(x) in ("unavailable","skip") for x in TASKS[key][0]
           if not (key == "L6" and x in ("S4","S5","GUIDE"))):
        return "必要输入不可用"
    if key in ("GUIDE","L6") and state("S3") != "advance":
        return "无达到开发门槛的 W，禁止打开确认集"
    if key == "L6" and ledger["SPLIT"].get("panel") == "none":
        return "无合规的外评界面，独立确认未决"
    return None

def allowed(key):
    if key in ("FINAL","SPLIT"):
        return {"done"}
    if key.startswith("S") and key[1:].isdigit():
        return ({"advance"} if key=="S1" else {"advance","negative","inconclusive"}) | {"unavailable"}
    return {"done","unavailable"}

def view(log):
    out = {}
    for k,(deps,label) in TASKS.items():
        if k in log:
            continue
        missing = [x for x in deps if x not in log]
        if missing:
            continue
        reason = skipped(k, log)
        out[k] = {"task":label,"action": "skip" if reason else "work",
                  "outcomes":["skip"] if reason else sorted(allowed(k)), "reason":reason}
    return out

def add(log,key,result,why,evidence,panel=None):
    todo=view(log)
    if key not in todo or result not in todo[key]["outcomes"]:
        raise ValueError(f"Not released, already closed or outcome not allowed: {key}/{result}")
    if not why.strip() or not evidence.strip():
        raise ValueError("A written decision and evidence path are required")
    if key=="SPLIT" and panel not in ("fresh","external","none"):
        raise ValueError("SPLIT requires --panel fresh|external|none")
    if key=="S6" and result=="advance" and log["SPLIT"]["panel"]!="fresh":
        raise ValueError("Previously inspected external data cannot confirm a fresh result")
    log[key] = dict(outcome=result, reason=why, evidence=evidence,
                    utc=datetime.now(timezone.utc).isoformat())
    if key=="SPLIT":
        log[key]["panel"]=panel

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state", type=Path, default=Path(__file__).resolve().parent/"results/ledger.json")
    sub=ap.add_subparsers(dest="verb", required=True)
    sub.add_parser("next")
    sub.add_parser("graph")
    r=sub.add_parser("record")
    r.add_argument("task",choices=TASKS)
    r.add_argument("outcome")
    r.add_argument("--why", required=True)
    r.add_argument("--evidence", required=True)
    r.add_argument("--panel",choices=["fresh","external","none"])
    args=ap.parse_args()
    if args.verb=="graph":
        print(json.dumps(TASKS,ensure_ascii=False,indent=2))
        return
    path=args.state
    path.parent.mkdir(parents=True,exist_ok=True)
    # Lock the containing directory, not a data file replaced by the next commit.
    fd=os.open(path.parent,os.O_RDONLY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX)
        log=json.loads(path.read_text()) if path.exists() else {}
        if args.verb=="record":
            try:
                add(log,args.task,args.outcome,args.why,args.evidence,args.panel)
            except ValueError as exc:
                ap.error(str(exc))
            tmp=path.with_suffix(".pending")
            tmp.write_text(json.dumps(log,ensure_ascii=False,indent=2)+"\n")
            os.replace(tmp,path)
        print(json.dumps({"finished":"FINAL" in log,"next":view(log)},ensure_ascii=False,indent=2))
    finally:
        os.close(fd)

if __name__=="__main__":
    main()
