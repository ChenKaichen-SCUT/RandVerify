"""Audit M2 evidence, arithmetic and regression cases without rerunning a solver."""
from fractions import Fraction
import json
from pathlib import Path
from traceback import extract_tb

from bench_m2 import programs, edit_campaign
from cases import skew
from frontend import Program
from engine import replay_file
from test_verifier import trusted_function

HERE = Path(__file__).resolve().parent


def require(value, label):
    if not value:
        raise ValueError(label)


def verify_failure(source, result):
    fn = trusted_function(source, "verify")
    w = result["witness"]
    inputs = dict(w["integers"])
    inputs.update(dict.fromkeys(w["true_flags"], True))
    try:
        fn(*[inputs.get(k,t()) for k,t in fn.__annotations__.items()])
    except AssertionError as exc:
        require(extract_tb(exc.__traceback__)[-1].lineno == result["line"], "native location")
    else:
        raise ValueError("unconfirmed witness")


def check_service(r):
    snapshots = {n:s for n,s,_ in edit_campaign() if n in ("one_shared_module","one_bad_contract")}
    error = r["errors"]["svc4.check"]
    w = error["witness"]
    args = w["integers"]
    pair = (args.get("order[0][0]",0),args.get("order[0][1]",0))
    order = pair,args.get("order[1]",0)
    for version,src in snapshots.items():
        env = {"__builtins__": {"tuple":tuple,"int":int}}
        # Fixed in-tree generators only. The report contributes data, never code.
        for module in ("common","rate0","svc4"):
            body = "\n".join("" if s.startswith("from ") else s for s in src[module].splitlines())
            exec(compile(body, "<service>", "exec", optimize=0), env)
        failed = None
        try:
            env["check"](order,args.get("price",0))
        except AssertionError as exc:
            failed = extract_tb(exc.__traceback__)[-1].lineno
        require(failed == (error["line"] if version=="one_bad_contract" else None), version)


def check_fonttools(result):
    from fontTools.misc.arrayTools import insetRect
    r = result["errors"]["geometry.verify"]
    w = r["witness"]["integers"]
    rect = tuple(w.get(k,0) for k in ("x0","y0","x1","y1"))
    u,v,a,b = insetRect(insetRect(rect,w.get("dx",0),w.get("dy",0)),-w.get("dx",0),-w.get("dy",0))
    require((u,v,a,b) == rect and a != rect[2]+1 and r["assertion"]=="w == x1 + 1","fontTools")


def audit():
    log = json.loads((HERE/"m2-results.json").read_text(encoding="utf-8"))
    supplement = json.loads((HERE/"skew-results.json").read_text(encoding="utf-8"))
    source = dict(programs())
    require(set(source)==set(log["methods"]), "missing main cases")
    require(set(supplement["cases"])=={"1","4","8","12","16","32","128"}, "missing skew cases")
    rows = dict(log["methods"])
    for k, row in supplement["cases"].items():
        rows["skew"+k] = row
        source["skew"+k] = skew(int(k))
    replays = 0
    checked_bounds = 0
    for name, row in rows.items():
        text = source[name]
        p = Program(text)
        require(len(p.nodes)==row["nodes"], name)
        require({"adaptive","adaptive-exact","m1","random"} <= row["methods"].keys(),name)
        for method,r in row["methods"].items():
            v = r["verdict"]
            if v == "FAIL":
                require(name == "parity12_fault", name)
                require(replay_file(p,r["witness"])["line"]==r["line"],name)
                verify_failure(text,r)
                replays += 1
            if v in ("VALID","PROBABLY_VALID"):
                require(name != "parity12_fault", name)
            if method == "adaptive":
                require(v in ("FAIL","VALID","PROBABLY_VALID"),name)
                if v=="PROBABLY_VALID" and name!="parity64":
                    b = r["random"]
                    d = sum(p.nodes[a.root].degree+p.nodes[a.root].flags.bit_count()
                            for a in p.obligations if a.kind=="equality")
                    bound = Fraction(d, 1 << b["bits_per_coordinate"])
                    require(bound == Fraction(r["error_upper"]) <= Fraction(1,10**12),name)
                    checked_bounds += 1
                if v=="VALID":
                    require(r["error_upper"]=="0", name)
    campaigns = log["incremental"]
    for name, (rebuilt, submitted) in {"cold":(1024,3072),"unchanged":(0,0),
          "one_shared_module":(16,32),"one_bad_contract":(1,1),"repaired":(1,0)}.items():
        r = campaigns[name]
        require((r["graphs_rebuilt"],r["submitted"]) == (rebuilt,submitted), name)
        require(r["reused"]+r["submitted"]==3072,name)
        if "full_rebuild" in r:
            require(r["verdict"] == r["full_rebuild"]["verdict"],name)
        require(r["verdict"]==("FAIL" if name=="one_bad_contract" else "PROBABLY_VALID"),name)
    check_service(campaigns["one_bad_contract"])
    check_service(campaigns["one_bad_contract"]["full_rebuild"])
    check_fonttools(log["external"]["fontTools_spec_edit"])
    for name, submitted, reused in [("initial",401,0),("extend",2,401),("unchanged",0,403),
                                   ("only_traces",0,3),("full_rebuild",403,0)]:
        r = log["matrix"][name]
        require((r["submitted"],r["reused"],r["verdict"])==(submitted,reused,"PROBABLY_VALID"),name)
    print(len(rows), "workloads,", replays, "arithmetic and 3 project counterexamples checked")
    print(checked_bounds, "recorded positive adaptive bounds checked; parity64 has timing only")
    print("Incremental counts and comparison against fresh sessions agree.")


if __name__ == "__main__":
    audit()
