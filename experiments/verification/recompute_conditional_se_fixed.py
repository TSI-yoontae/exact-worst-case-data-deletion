#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit


def recompute(evidence, out):
    reference=json.loads((evidence/"conditional_standard_errors.json").read_text())
    arrays=np.load(evidence/"conditional_score_inputs.npz")
    rows=[]
    for key,ref in reference.items():
        x,y,offset=(arrays[f"{key}__{name}"] for name in ("x","y","offset"))
        n=len(x)
        ridge=ref["ridge"]
        if ref["kind"]=="ols":
            theta=float(np.dot(x,y-offset)/(np.dot(x,x)+ridge))
            score=x*(offset+x*theta-y)
            curvature=float(ridge+np.dot(x,x))
        elif ref["kind"]=="logistic":
            f=lambda t:ridge*t+np.sum(x*(expit(offset+x*t)-y))
            step=1.0
            while f(-step)>0 or f(step)<0:
                step*=2
                if step>1e8:
                    raise RuntimeError("Could not bracket finite coefficient")
            theta=float(brentq(f,-step,step,xtol=2e-12,rtol=2e-12))
            p=expit(offset+x*theta)
            score=x*(p-y)
            curvature=float(ridge+np.sum(x*x*p*(1-p)))
        else:
            raise ValueError(ref["kind"])
        centered=score-score.mean()
        se=float(np.sqrt((n/(n-1))*np.dot(centered,centered))/curvature)
        rows.append(dict(task=key,n=n,full_theta=theta,conditional_se=se,
                         coefficient_difference=theta-ref["full_theta"],se_difference=se-ref["conditional_se"]))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",newline="") as fh:
        writer=csv.DictWriter(fh,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary=dict(tasks=len(rows),max_abs_coefficient_difference=max(abs(r["coefficient_difference"]) for r in rows),max_abs_se_difference=max(abs(r["se_difference"]) for r in rows))
    if len(rows) != 12 or any(not (abs(r["coefficient_difference"]) < 1e-10 and abs(r["se_difference"]) < 1e-10) for r in rows):
        raise ValueError(f"Fixed-input estimates differ from the reference: {summary}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check conditional diagnostics using fixed score inputs.")
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(recompute(args.evidence, args.out), indent=2))
