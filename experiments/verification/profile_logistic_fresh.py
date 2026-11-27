#!/usr/bin/env python3
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

THREAD_KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
for _key in THREAD_KEYS:
    os.environ[_key] = "1"


def worker(n, rep, code_root):
    import numpy as np
    import psutil
    import scipy
    from scipy.special import expit
    sys.path.insert(0, str(code_root.resolve()))
    from model.osif_core import ScalarMModel, solve_score_root
    proc = psutil.Process()
    rss = lambda: proc.memory_info().rss/1024**2

    baseline=rss()
    stage_start=time.perf_counter()
    seed=20260730+n
    rng=np.random.default_rng(seed)
    x=rng.normal(size=n)
    eta=1.25*x
    y=(rng.random(n)<expit(eta)).astype(float)
    del eta
    offset=np.zeros(n,dtype=float)
    model=ScalarMModel(x,y,offset,'logistic',reg=n*1e-3)
    generation_seconds=time.perf_counter()-stage_start
    after_generation=rss()
    reg=n*1e-3
    k=max(1,int(round(.01*n)))
    full_evals=0
    def full_f(theta):
        nonlocal full_evals
        full_evals+=1
        return reg*theta+float(np.sum(model.score(theta)))
    stage_start=time.perf_counter()
    theta0=solve_score_root(full_f,center=0.0,nonsmooth=False,tol=1e-11)
    full_fit_seconds=time.perf_counter()-stage_start
    after_full_fit=rss()
    evals=0
    score_seconds=0.0
    select_seconds=0.0
    def envelope(theta):
        nonlocal evals,score_seconds,select_seconds
        evals+=1
        t=time.perf_counter()
        s=model.score(theta)
        score_seconds+=time.perf_counter()-t
        t=time.perf_counter()
        idx=np.argpartition(s,n-k)[n-k:]
        select_seconds+=time.perf_counter()-t
        return reg*theta+float(np.sum(s)-np.sum(s[idx]))
    stage_start=time.perf_counter()
    theta=solve_score_root(envelope,center=theta0,nonsmooth=False,tol=1e-9)
    solve_seconds=time.perf_counter()-stage_start
    peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0
    after_solve=rss()
    timed_evals=evals
    timed_score_seconds=score_seconds
    timed_select_seconds=select_seconds
    residual=envelope(theta)
    out=dict(rep=rep,n=n,k=k,alpha=k/n,seed=seed,ridge=reg,full_theta=theta0,endpoint_theta=theta,
             generation_seconds=generation_seconds,full_fit_seconds=full_fit_seconds,solve_seconds=solve_seconds,
             timed_envelope_evaluations=timed_evals,full_fit_evaluations=full_evals,
             timed_score_seconds=timed_score_seconds,timed_selection_seconds=timed_select_seconds,
             timed_other_seconds=max(0.,solve_seconds-timed_score_seconds-timed_select_seconds),
             residual_after_timing=residual,baseline_rss_mib=baseline,after_generation_rss_mib=after_generation,
             after_full_fit_rss_mib=after_full_fit,after_solve_rss_mib=after_solve,
             peak_worker_rss_mib_through_solve=peak_rss_mib)
    print(json.dumps(out),flush=True)


def main():
    ap=argparse.ArgumentParser(description='Fresh-process profiling of the supplied 10M-row logistic envelope benchmark.')
    ap.add_argument("--out",type=Path)
    ap.add_argument("--code-root",type=Path,required=True)
    ap.add_argument("--n",type=int,default=10_000_000)
    ap.add_argument("--repetitions",type=int,default=3)
    ap.add_argument("--worker",action="store_true")
    ap.add_argument("--rep",type=int,default=1)
    args=ap.parse_args()
    if args.n < 2 or args.repetitions < 1:
        ap.error("--n must be at least 2 and --repetitions must be positive")
    if args.worker:
        worker(args.n,args.rep,args.code_root)
        return
    if args.out is None:
        ap.error("--out is required")
    args.out.mkdir(parents=True,exist_ok=True)
    import numpy as np
    import psutil
    import scipy
    import hashlib
    available=psutil.virtual_memory().available
    if available<max(1_000_000_000,80*args.n):
        raise RuntimeError("insufficient available memory for requested profile")
    cpu_lines=[line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")]
    metadata=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,psutil=psutil.__version__,platform=platform.platform(),cpu_model=cpu_lines[0] if cpu_lines else platform.processor(),logical_cpu_count=os.cpu_count(),affinity_cpu_count=len(os.sched_getaffinity(0)),physical_memory_bytes=psutil.virtual_memory().total,available_memory_bytes_before=available,thread_settings={k:os.environ[k] for k in THREAD_KEYS},
                  seed=20260730+args.n,root_solver="SciPy brentq with original one-sided geometric bracket, initial step 1, doubling, at most 100 expansion iterations",full_fit_xtol=1e-11,full_fit_rtol=1e-11,envelope_xtol=1e-9,envelope_rtol=1e-9,brent_maxiter=200,
                  timing_scope="generation allocates x, eta, y and offset; full fit solves the all-row score; solve times only score-envelope bracket and Brent iterations including score and top-k selection. No deleted-set recovery. Diagnostic residual is evaluated after timing and excluded from evaluation counts.",
                  memory_scope="resource.getrusage(RUSAGE_SELF).ru_maxrss captured immediately after the timed endpoint solve, Linux KiB converted to MiB. High-water mark for the whole fresh worker through solve, including imports, generation and full fit. Stage RSS snapshots are current resident sizes, not stage-specific peaks.",
                  relationship_to_original="Imports original osif_core.py ScalarMModel and solve_score_root without changes. Matches experiment_scalability.py generation including model validation and benchmark_full score/selection/root rules, while separating stages and counting only timed envelope calls. New environment measurements; not reproduction of the old 1.49-second timing.",
                  code_sha256={str(p.relative_to(args.code_root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.code_root/"model/osif_core.py",args.code_root/"experiments/tasks/experiment_scalability.py")})
    (args.out/"logistic_profile_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    rows=[]
    for rep in range(1,args.repetitions+1):
        cmd=[sys.executable,str(Path(__file__).resolve()),"--worker","--code-root",str(args.code_root.resolve()),"--n",str(args.n),"--rep",str(rep)]
        proc=subprocess.run(cmd,check=True,capture_output=True,text=True,env=os.environ.copy())
        row=json.loads(proc.stdout)
        rows.append(row)
        (args.out/f"logistic_profile_run_{rep}.json").write_text(json.dumps(row,indent=2)+"\n")
        with (args.out/"logistic_profile_runs.csv").open("w",newline="") as fh:
            writer=csv.DictWriter(fh,fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps(row),flush=True)
    summary=dict(n=args.n,repetitions=len(rows),median_generation_seconds=float(np.median([r["generation_seconds"] for r in rows])),median_full_fit_seconds=float(np.median([r["full_fit_seconds"] for r in rows])),median_solve_seconds=float(np.median([r["solve_seconds"] for r in rows])),min_solve_seconds=min(r["solve_seconds"] for r in rows),max_solve_seconds=max(r["solve_seconds"] for r in rows),max_peak_worker_rss_mib=max(r["peak_worker_rss_mib_through_solve"] for r in rows),timed_envelope_evaluations=[r["timed_envelope_evaluations"] for r in rows],max_abs_residual=max(abs(r["residual_after_timing"]) for r in rows),endpoint_range=max(r["endpoint_theta"] for r in rows)-min(r["endpoint_theta"] for r in rows))
    (args.out/"logistic_profile_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
