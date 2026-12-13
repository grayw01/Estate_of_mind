"""Cold vs warm experiment: how fast is Lambda when requests arrive ONE AFTER
ANOTHER, with and without a ready container, at different memory sizes?

For each memory size ("arm") the script does this:
  COLD:  repeat --cold times: reset the function (memory setting + random env
         var, which kills every warm container), then send ONE request. That
         request always has to start a fresh container: download the
         artifacts, import scikit-learn, load the model.
  WARM:  right after the last cold request, the container is loaded and idle,
         so the script sends --warm requests in a row (one at a time) to
         measure the warm state.
Runs go arm by arm in a random order each run, so time-of-day drift is not
tied to one memory size.

At the end it prints and saves a VERDICT on the three-part hypothesis:
users will not perceive a meaningful difference (a) between cold and warm
requests, (b) between memory sizes on warm requests, (c) between memory sizes
on cold requests. The thresholds are --tol-cold-warm-ms, --tol-warm-mem-ms and
--tol-cold-mem-ms; set them BEFORE the full run.

OPTIONAL (--natural N): "natural" cold starts. A forced cold start (config
update) is not identical to a real one after idle time. With --natural, each
arm gets one priming request, then N requests spaced --natural-gap-min
minutes apart. Whether each one was really cold is recorded in server_cold.
This takes hours (arms x N x gap), so run it from a laptop, not CloudShell.

Uses the AWS login and default region already active in this terminal
(CloudShell sets both automatically). Run:

    pip install requests boto3 pandas matplotlib
    python loadtest.py --runs 1 --cold 2 --warm 5     # small test first
    python loadtest.py                                # full run
    python loadtest.py --summarize-only               # redraw from saved CSVs

Outputs in raw/:
    results.csv          one row per request
    lambda_reports.csv   Lambda's own REPORT numbers (init, duration, billed,
                         max memory); join to results.csv on request_id
    results_setup.txt    record of the setup for the report's procedure section
                         (includes the hypothesis thresholds used)
    summary.csv          per arm and kind: p50/p95/max per run with run-to-run
                         spread, POOLED p50/p95 over all runs, Lambda-reported
                         Init Duration, share under the latency threshold, cost
    hypothesis_verdict.txt  verdict for parts (a), (b), (c) and overall
    summary.png          chart: cold latency, warm latency, Lambda-reported
                         init duration, cost per 1,000 requests
"""
import argparse
import csv
import os
import platform
import random
import sys
import time
import uuid
from datetime import datetime, timezone

import boto3
import requests
from botocore.exceptions import (BotoCoreError, ClientError,
                                 NoCredentialsError)

ap = argparse.ArgumentParser()
ap.add_argument("--api", default=None,
                help="API base URL; if omitted, read from the CloudFormation stack")
ap.add_argument("--stack", default="estateofmind")
ap.add_argument("--function", default="estateofmind-predict")
# memory sizes in MB; several sizes give a curve instead of one yes/no
ap.add_argument("--arms", default="256,512,1024,2048")
ap.add_argument("--runs", type=int, default=3)
# forced cold starts per arm per run (each one needs a slow reset, so keep modest)
ap.add_argument("--cold", type=int, default=10)
# consecutive warm requests per arm per run, sent after the last cold start
ap.add_argument("--warm", type=int, default=100)
# optional natural-cold-start phase (0 = skip); see the docstring
ap.add_argument("--natural", type=int, default=0)
ap.add_argument("--natural-gap-min", type=float, default=15)
ap.add_argument("--out", default="raw/results.csv")
# where this script runs (CloudShell, laptop...); recorded as a validity factor
ap.add_argument("--client", default="unspecified")
# the "fast enough" line used for the share-under-threshold column
ap.add_argument("--sla-ms", type=float, default=1000)
# "little difference from a human perspective" thresholds; set BEFORE the full run
ap.add_argument("--tol-cold-warm-ms", type=float, default=1000)  # (a)
ap.add_argument("--tol-warm-mem-ms", type=float, default=100)    # (b)
ap.add_argument("--tol-cold-mem-ms", type=float, default=1000)   # (c)
# skip the experiment and just rebuild the summary/chart from existing CSVs
ap.add_argument("--summarize-only", action="store_true")
a = ap.parse_args()

# Approximate Lambda prices (x86), used ONLY for the cost estimate. Check the
# current prices for your region before quoting a dollar figure.
PRICE_PER_GB_S = 0.0000166667
PRICE_PER_REQUEST = 0.0000002


def hypothesis_verdicts(df, out_dir):
    """Print and save verdicts for the three-part hypothesis:
         (a) cold and warm requests differ by less than --tol-cold-warm-ms
         (b) memory size changes WARM p95 by less than --tol-warm-mem-ms
         (c) memory size changes COLD p95 by less than --tol-cold-mem-ms
    Uses client-side latency. Failed requests are counted as slower than every
    success, so failures cannot hide inside a percentile."""
    import math

    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    def pct(vals, q):
        """Nearest-rank percentile (works with infinity for failed requests)."""
        v = sorted(vals)
        return v[max(0, math.ceil(q * len(v)) - 1)]

    def fmt(x):
        return "FAILED" if math.isinf(x) else f"{x:,.0f} ms"

    def sub(x, y):
        return math.inf if math.isinf(x) or math.isinf(y) else x - y

    def spread(vals):
        return math.inf if any(math.isinf(v) for v in vals) else max(vals) - min(vals)

    def judge(pooled, per_run, thr):
        """SUPPORTED only if the pooled value AND every run are under the
        threshold; REFUTED only if the pooled value AND every run are not;
        otherwise CONDITIONAL."""
        if not per_run:
            return "CANNOT EVALUATE"

        def ok(x):
            return x < thr
        if ok(pooled) and all(ok(x) for x in per_run):
            return "SUPPORTED"
        if (not ok(pooled)) and not any(ok(x) for x in per_run):
            return "REFUTED"
        return "CONDITIONAL"

    say("\n=== HYPOTHESIS VERDICT (client-side latency, p95) ===")
    say("Claim: users will not perceive a meaningful difference")
    say(f"  (a) between cold and warm requests        (under {a.tol_cold_warm_ms:g} ms)")
    say(f"  (b) between memory sizes, warm requests   (under {a.tol_warm_mem_ms:g} ms)")
    say(f"  (c) between memory sizes, cold requests   (under {a.tol_cold_mem_ms:g} ms)")
    say("Rule: a part is SUPPORTED only if the pooled result AND every run are under")
    say("its threshold, REFUTED only if the pooled result AND every run are not,")
    say("otherwise CONDITIONAL. Overall: SUPPORTED if all three parts are; REFUTED")
    say("if any part is; otherwise CONDITIONAL.")
    say("If these thresholds were changed after seeing the data, say so in the report.")

    # ---- keep only valid rows; failures stay (they count as slowest) ----
    d = df[df["kind"].isin(["cold", "warm"])].copy()
    sc = d["server_cold"].astype(bool)
    good = d["status"] == 200
    bad_cold = good & (d["kind"] == "cold") & (~sc)
    bad_warm = good & (d["kind"] == "warm") & sc
    say(f"\nexcluded: {int(bad_cold.sum())} 'cold' requests that were not cold, "
        f"{int(bad_warm.sum())} 'warm' requests that were cold")
    d = d[~(bad_cold | bad_warm)]
    if d.empty:
        say("No valid rows to judge.")
        return

    lat = {}
    for (arm, kind, run), g in d.groupby(["arm_mb", "kind", "run"]):
        lat[(int(arm), kind, int(run))] = [
            ms if st == 200 else math.inf
            for ms, st in zip(g["client_ms"], g["status"])]
    arms = sorted({k[0] for k in lat})
    runs = sorted({k[2] for k in lat})
    pooled = {}
    for (arm, kind, run), v in lat.items():
        pooled.setdefault((arm, kind), []).extend(v)
    p95 = {k: pct(v, 0.95) for k, v in pooled.items()}
    p50 = {k: pct(v, 0.50) for k, v in pooled.items()}
    r95 = {k: pct(v, 0.95) for k, v in lat.items()}

    say("\nPooled over all runs (failed requests count as the slowest;")
    say("FAILED means enough requests failed that this percentile is itself a failure):")
    say(f"{'memory':>7} {'kind':>5} {'requests':>9} {'failed':>7} "
        f"{'p50':>12} {'p95':>12}  per-run p95")
    for m in arms:
        for kind in ("cold", "warm"):
            if (m, kind) not in pooled:
                continue
            v = pooled[(m, kind)]
            per = [fmt(r95[(m, kind, r)]) for r in runs if (m, kind, r) in r95]
            say(f"{m:>5} MB {kind:>5} {len(v):>9} "
                f"{sum(1 for x in v if math.isinf(x)):>7} "
                f"{fmt(p50[(m, kind)]):>12} {fmt(p95[(m, kind)]):>12}  "
                + ", ".join(per))

    runs_per = {k: len([r for r in runs if (k[0], k[1], r) in lat])
                for k in pooled}
    if min(runs_per.values()) < 3:
        say("\nWARNING: fewer than 3 runs for some arm. Treat this verdict as "
            "provisional (the assignment asks for at least 3 runs).")
    n_cold = min((len(v) for k, v in pooled.items() if k[1] == "cold"), default=0)
    if 0 < n_cold < 20:
        say(f"NOTE: only {n_cold} cold requests in the smallest arm, so its p95 "
            "is close to the maximum.")

    # ---- (a) cold vs warm, at each memory size ----
    say("\n(a) cold vs warm, p95 difference at each memory size")
    a_rows = []
    for m in arms:
        if (m, "cold") in p95 and (m, "warm") in p95:
            pool = sub(p95[(m, "cold")], p95[(m, "warm")])
            per = [sub(r95[(m, "cold", r)], r95[(m, "warm", r)]) for r in runs
                   if (m, "cold", r) in r95 and (m, "warm", r) in r95]
            v = judge(pool, per, a.tol_cold_warm_ms)
            a_rows.append(v)
            say(f"  {m} MB: pooled {fmt(pool)}; per run "
                f"{[fmt(x) for x in per]} -> {v}")
    if not a_rows:
        va = "CANNOT EVALUATE"
    elif all(v == "SUPPORTED" for v in a_rows):
        va = "SUPPORTED"
    elif all(v == "REFUTED" for v in a_rows):
        va = "REFUTED"
    else:
        va = "CONDITIONAL"
    say(f"  part (a): {va}")

    # ---- (b) and (c): spread across memory sizes ----
    def across_memory(kind, thr, label):
        say(f"\n{label}: spread of p95 across memory sizes ({kind} requests)")
        have = [m for m in arms if (m, kind) in p95]
        if len(have) < 2:
            say("  cannot evaluate: need at least two memory sizes")
            return "CANNOT EVALUATE"
        pool = spread([p95[(m, kind)] for m in have])
        per = []
        for r in runs:
            vals = [r95[(m, kind, r)] for m in arms if (m, kind, r) in r95]
            if len(vals) >= 2:
                per.append(spread(vals))
        v = judge(pool, per, thr)
        say("  pooled p95 by memory: " + ", ".join(
            f"{m} MB = {fmt(p95[(m, kind)])}" for m in have))
        say(f"  pooled spread {fmt(pool)}; per run {[fmt(x) for x in per]} -> {v}")
        if len(have) > 2:
            say(f"  (without the smallest size, {have[0]} MB, the pooled spread "
                f"is {fmt(spread([p95[(m, kind)] for m in have[1:]]))})")
        return v

    vb = across_memory("warm", a.tol_warm_mem_ms, "(b)")
    vc = across_memory("cold", a.tol_cold_mem_ms, "(c)")

    parts = [va, vb, vc]
    if all(v == "SUPPORTED" for v in parts):
        overall = "SUPPORTED"
    elif any(v == "REFUTED" for v in parts):
        overall = "REFUTED"
    elif any(v == "CANNOT EVALUATE" for v in parts):
        overall = "CANNOT EVALUATE (missing data)"
    else:
        overall = "CONDITIONAL"
    say(f"\nOVERALL: {overall}   (a) {va}  (b) {vb}  (c) {vc}")

    path = os.path.join(out_dir, "hypothesis_verdict.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"saved {path}")


def summarize(out_path):
    """Read the saved CSVs, print a table, save summary.csv and summary.png.
    Per-run percentiles show the run-to-run spread; pooled percentiles (all
    runs together) are steadier, because a p95 from only 10 samples is
    basically the maximum. Failed requests count as misses against the
    latency threshold."""
    try:
        import pandas as pd
        import matplotlib
        matplotlib.use("Agg")  # no display needed (CloudShell has none)
        import matplotlib.pyplot as plt
    except ImportError:
        print("Skipping summary: run `pip install pandas matplotlib` then "
              "`python loadtest.py --summarize-only`.")
        return

    out_dir = os.path.dirname(out_path) or "."
    df = pd.read_csv(out_path)
    # the priming request of the natural phase only creates the container
    df = df[df["kind"] != "natural_prime"].copy()
    if df.empty:
        print("No rows to summarize.")
        return
    # server_cold is saved as text; turn it into True/False
    df["server_cold"] = df["server_cold"].astype(str).str.lower().eq("true")

    # join Lambda's own numbers (init duration, billed time) when available
    rep_path = os.path.join(out_dir, "lambda_reports.csv")
    have_cost = have_init = False
    if os.path.exists(rep_path):
        rep = pd.read_csv(rep_path)
        df = df.merge(rep, on="request_id", how="left")
        df["billed_ms"] = pd.to_numeric(df["billed_ms"], errors="coerce")
        df["init_duration_ms"] = pd.to_numeric(df["init_duration_ms"],
                                               errors="coerce")
        # estimated cost of each request: billed time x memory + request fee
        df["cost_usd"] = (df["billed_ms"] / 1000 * df["arm_mb"] / 1024
                          * PRICE_PER_GB_S + PRICE_PER_REQUEST)
        have_cost = df["cost_usd"].notna().any()
        # Init Duration only exists on cold starts
        have_init = df.loc[df["kind"] == "cold",
                           "init_duration_ms"].notna().any()

    # ---- one row per (arm, kind, run) ----
    rows = []
    for (arm, kind, run), g in df.groupby(["arm_mb", "kind", "run"]):
        ok = g.loc[g["status"] == 200, "client_ms"]
        rows.append({
            "arm_mb": arm, "kind": kind, "run": run,
            "requests": len(g),
            "errors": int((g["status"] != 200).sum()),
            "served_cold": int(g["server_cold"].sum()),
            "p50": ok.quantile(0.50) if len(ok) else float("nan"),
            "p95": ok.quantile(0.95) if len(ok) else float("nan"),
            "max": ok.max() if len(ok) else float("nan"),
            # errors count as misses, so they cannot hide inside the percentile
            "pct_under_sla": 100 * (ok <= a.sla_ms).sum() / len(g),
        })
    per_run = pd.DataFrame(rows)

    # ---- collapse the runs: median plus min-max spread across runs ----
    summary = (per_run.groupby(["arm_mb", "kind"])
               .agg(runs=("run", "nunique"),
                    requests=("requests", "sum"),
                    errors=("errors", "sum"),
                    served_cold=("served_cold", "sum"),
                    p50_median=("p50", "median"), p50_min=("p50", "min"),
                    p50_max=("p50", "max"),
                    p95_median=("p95", "median"), p95_min=("p95", "min"),
                    p95_max=("p95", "max"),
                    worst_ms=("max", "max"),
                    pct_under_sla_min=("pct_under_sla", "min"))
               .reset_index())

    # ---- pooled percentiles: every successful request of an arm together ----
    pooled = (df[df["status"] == 200].groupby(["arm_mb", "kind"])["client_ms"]
              .agg(pooled_n="count",
                   pooled_p50=lambda s: s.quantile(0.50),
                   pooled_p95=lambda s: s.quantile(0.95))
              .reset_index())
    summary = summary.merge(pooled, on=["arm_mb", "kind"], how="left")

    # ---- Lambda-reported Init Duration (server side, no network noise) ----
    per_run_init = None
    if have_init:
        ci = df[(df["kind"] == "cold") & df["init_duration_ms"].notna()]
        init_rows = []
        for (arm, run), g in ci.groupby(["arm_mb", "run"]):
            s = g["init_duration_ms"]
            init_rows.append({"arm_mb": arm, "run": run,
                              "p50": s.quantile(0.50),
                              "p95": s.quantile(0.95)})
        per_run_init = pd.DataFrame(init_rows)
        pooled_init = (ci.groupby("arm_mb")["init_duration_ms"]
                       .agg(init_pooled_p50=lambda s: s.quantile(0.50),
                            init_pooled_p95=lambda s: s.quantile(0.95))
                       .reset_index())
        pooled_init["kind"] = "cold"
        summary = summary.merge(pooled_init, on=["arm_mb", "kind"],
                                how="left")

    if have_cost:
        cost = (df.groupby(["arm_mb", "kind"])["cost_usd"].mean() * 1000)
        cost = cost.rename("est_cost_per_1000_usd").reset_index()
        summary = summary.merge(cost, on=["arm_mb", "kind"], how="left")

    sum_path = os.path.join(out_dir, "summary.csv")
    summary.round(4).to_csv(sum_path, index=False)
    print(f"\nSummary (ms; spread = min to max across runs; "
          f"threshold = {a.sla_ms:.0f} ms):")
    print(summary.round(3).to_string(index=False))
    hypothesis_verdicts(df, out_dir)

    # ---- chart ----
    arms_sorted = sorted(df["arm_mb"].unique())
    xpos = {m: i for i, m in enumerate(arms_sorted)}

    def draw(ax, sub, title, ylabel, show_sla):
        """p50 (blue) and p95 (orange) per arm. Dots are single runs, the line
        joins the median across runs, the band is the min-max spread. The red
        dashed line is the latency threshold from the hypothesis."""
        for stat, color in (("p50", "tab:blue"), ("p95", "tab:orange")):
            xs, med, lo, hi = [], [], [], []
            for m in arms_sorted:
                vals = sub.loc[sub["arm_mb"] == m, stat].dropna()
                if vals.empty:
                    continue
                xs.append(xpos[m])
                med.append(vals.median())
                lo.append(vals.min())
                hi.append(vals.max())
                # small horizontal jitter so overlapping runs stay visible
                jit = [xpos[m] + random.uniform(-0.07, 0.07) for _ in vals]
                ax.scatter(jit, vals, color=color, alpha=0.6, s=28, zorder=3)
            ax.plot(xs, med, color=color, marker="o", label=stat, zorder=2)
            ax.fill_between(xs, lo, hi, color=color, alpha=0.15, zorder=1)
        if show_sla:
            ax.axhline(a.sla_ms, color="red", linestyle="--", linewidth=1,
                       label=f"threshold {a.sla_ms:.0f} ms")
        ax.set_xticks(range(len(arms_sorted)))
        ax.set_xticklabels([str(m) for m in arms_sorted])
        ax.set_xlabel("Lambda memory (MB)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()

    def draw_cost(ax):
        """Estimated cost per 1,000 requests, cold and warm side by side."""
        width = 0.38
        for k, (kind, color) in enumerate((("cold", "tab:red"),
                                           ("warm", "tab:green"))):
            sub = summary[summary["kind"] == kind]
            xs = [xpos[m] + (k - 0.5) * width for m in sub["arm_mb"]]
            ax.bar(xs, sub["est_cost_per_1000_usd"], width=width,
                   color=color, alpha=0.8, label=kind)
        ax.set_xticks(range(len(arms_sorted)))
        ax.set_xticklabels([str(m) for m in arms_sorted])
        ax.set_xlabel("Lambda memory (MB)")
        ax.set_ylabel("estimated USD per 1,000 requests")
        ax.set_title("Estimated cost")
        ax.grid(alpha=0.3, axis="y")
        ax.legend()

    panels = ["cold", "warm"] + (["init"] if have_init else []) \
        + (["cost"] if have_cost else [])
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 5))
    for ax, p in zip(list(axes), panels):
        if p == "cold":
            draw(ax, per_run[per_run["kind"] == "cold"],
                 "Cold start: client latency", "ms (request to response)",
                 True)
        elif p == "warm":
            draw(ax, per_run[per_run["kind"] == "warm"],
                 "Warm state: client latency", "ms (request to response)",
                 True)
        elif p == "init":
            draw(ax, per_run_init, "Cold start: Lambda-reported Init Duration",
                 "ms (from REPORT log)", False)
        else:
            draw_cost(ax)
    fig.suptitle("Latency and cost by Lambda memory size "
                 "(dots = single runs, band = min-max across runs)")
    fig.tight_layout()
    png_path = os.path.join(out_dir, "summary.png")
    fig.savefig(png_path, dpi=150)
    print(f"\nsaved {sum_path} and {png_path}")
    if have_cost:
        print("Note: cost uses Billed Duration from the REPORT lines. Check "
              "that a cold request's billed time includes its init phase "
              "before quoting these numbers.")


# rebuild the chart from saved data without touching AWS
if a.summarize_only:
    summarize(a.out)
    sys.exit(0)

# ---- use the login and region that are already present ----
session = boto3.Session()
region = session.region_name
if not region:
    sys.exit("No default AWS region found. Set one with `aws configure` or "
             "`export AWS_DEFAULT_REGION=us-east-2`, then run again.")
try:
    ident = session.client("sts").get_caller_identity()
except NoCredentialsError:
    sys.exit("No AWS credentials found. In CloudShell they are automatic; on a "
             "laptop copy the lab's access key, secret and session token.")
except (ClientError, BotoCoreError) as e:
    sys.exit(f"AWS login failed ({e}). Session tokens expire, so sign in "
             "again and copy fresh credentials.")
print(f"Using account {ident['Account']} in region {region}")

lam = session.client("lambda")
waiter = lam.get_waiter("function_updated_v2")

api = a.api
if not api:
    try:
        stack = session.client("cloudformation").describe_stacks(
            StackName=a.stack)["Stacks"][0]
        api = next(o["OutputValue"] for o in stack.get("Outputs", [])
                   if o["OutputKey"] == "ApiUrl")
    except (ClientError, StopIteration):
        sys.exit(f"Could not find stack '{a.stack}' with an ApiUrl output in "
                 f"{region}. Pass the URL with --api.")
URL = api.rstrip("/") + "/predict"
print("Testing", URL)

BODY = {"iso": "AUT", "year": 2021}

arms = [int(x) for x in a.arms.split(",")]
n_updates = a.runs * len(arms) * a.cold
n_requests = a.runs * len(arms) * (a.cold + a.warm)
print(f"Plan: {n_requests} requests, {n_updates} configuration updates"
      + (f", plus a natural phase of about "
         f"{len(arms) * a.natural * a.natural_gap_min / 60:.1f} hours"
         if a.natural else ""))
# CloudShell ends a session after 20-30 minutes without keyboard or pointer
# activity; a running process does NOT count as activity.
print("Reminder: in CloudShell, keep typing or clicking in the tab during a "
      "long run, or the session (and this script) ends.")


def configure(mem):
    """Set memory plus a fresh env nonce so no warm container survives."""
    cfg = lam.get_function_configuration(FunctionName=a.function)
    env = dict(cfg.get("Environment", {}).get("Variables", {}))
    env["DEPLOY_NONCE"] = uuid.uuid4().hex
    lam.update_function_configuration(
        FunctionName=a.function, MemorySize=mem,
        Environment={"Variables": env})
    waiter.wait(FunctionName=a.function)
    time.sleep(2)


def hit():
    """Send one request and time it from the client side."""
    t = time.perf_counter()
    try:
        r = requests.post(URL, json=BODY, timeout=60)
        ms = (time.perf_counter() - t) * 1000
        meta = r.json().get("meta", {}) if r.ok else {}
        return r.status_code, ms, meta
    except requests.RequestException:
        return 0, (time.perf_counter() - t) * 1000, {}


def fixed_facts():
    """Fixed facts about the deployment, for the threats-to-validity section.
    Every lookup is best-effort: a permission error just skips that line."""
    lines = []
    try:
        cfg = lam.get_function_configuration(FunctionName=a.function)
        lines.append(f"lambda_runtime: {cfg.get('Runtime')}")
        lines.append(f"lambda_architecture: {cfg.get('Architectures')}")
        lines.append(f"lambda_code_size_bytes (zipped): {cfg.get('CodeSize')}")
        lines.append(f"lambda_timeout_s: {cfg.get('Timeout')}")
        env = cfg.get("Environment", {}).get("Variables", {})
        bucket = env.get("ARTIFACT_BUCKET")
        prefix = env.get("ARTIFACT_PREFIX", "")
        if bucket:
            # sizes of the files each new container downloads at cold start
            s3 = session.client("s3")
            for name in ("model.joblib", "scaler.json", "features.npy",
                         "index.json", "top_features.json"):
                try:
                    h = s3.head_object(Bucket=bucket, Key=prefix + name)
                    lines.append(f"artifact_{name}_bytes: {h['ContentLength']}")
                except ClientError:
                    lines.append(f"artifact_{name}_bytes: unavailable")
    except (ClientError, BotoCoreError) as e:
        lines.append(f"lambda_config_lookup_failed: {e}")
    lines.append(f"client: {a.client}")
    lines.append(f"client_os: {platform.platform()}")
    lines.append(f"client_python: {platform.python_version()}")
    return lines


# Lambda's REPORT line looks like (tab separated):
#   REPORT RequestId: <id>  Duration: 3.2 ms  Billed Duration: 4 ms
#   Memory Size: 512 MB  Max Memory Used: 120 MB  Init Duration: 610.5 ms
# Init Duration only appears on cold starts.
def parse_report(message):
    parts = message.strip().split("\t")
    fields = {}
    for p in parts:
        key, _, val = p.partition(": ")
        fields[key.strip()] = val.split()[0] if val.split() else ""
    rid = fields.get("REPORT RequestId")
    if not rid:
        return None
    return {
        "request_id": rid,
        "init_duration_ms": fields.get("Init Duration", ""),
        "duration_ms": fields.get("Duration", ""),
        "billed_ms": fields.get("Billed Duration", ""),
        "mem_size_mb": fields.get("Memory Size", ""),
        "max_mem_used_mb": fields.get("Max Memory Used", ""),
    }


def fetch_reports(wanted_ids, start_ms, end_ms):
    """Pull REPORT lines from CloudWatch Logs for the requests we made.
    Log lines can take up to a minute or two to become searchable, so the
    first wait is long and the loop only gives up after three rounds in a row
    with nothing new. Returns {request_id: report dict}."""
    logs = session.client("logs")
    group = f"/aws/lambda/{a.function}"
    found = {}
    stale_rounds = 0
    for attempt in range(10):
        time.sleep(20 if attempt else 60)  # first wait is longer
        before = len(found)
        pager = logs.get_paginator("filter_log_events")
        for page in pager.paginate(logGroupName=group,
                                   filterPattern='"REPORT RequestId"',
                                   startTime=start_ms, endTime=end_ms):
            for ev in page["events"]:
                rep = parse_report(ev["message"])
                if rep and rep["request_id"] in wanted_ids:
                    found[rep["request_id"]] = rep
        print(f"  log fetch {attempt + 1}: {len(found)}/{len(wanted_ids)} found")
        if len(found) >= len(wanted_ids):
            break
        stale_rounds = stale_rounds + 1 if len(found) == before else 0
        if stale_rounds >= 3:  # three rounds with no new lines: stop waiting
            break
    return found


os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
fields = ["run", "arm_mb", "iter", "kind", "seq", "status", "client_ms",
          "server_cold", "init_ms", "handler_ms", "request_id", "utc"]

setup_path = os.path.splitext(a.out)[0] + "_setup.txt"
t_start_ms = int(time.time() * 1000)

# a short record of the setup, for the report's procedure section (no account id)
with open(setup_path, "w") as f:
    f.write(f"started_utc: {datetime.now(timezone.utc).isoformat()}\n"
            f"region: {region}\nfunction: {a.function}\narms_mb: {a.arms}\n"
            f"runs: {a.runs}\ncold_per_arm_per_run: {a.cold}\n"
            f"consecutive_warm_per_arm_per_run: {a.warm}\n"
            f"natural_per_arm: {a.natural}\n"
            f"natural_gap_min: {a.natural_gap_min}\n"
            f"latency_threshold_ms: {a.sla_ms}\nrequest_body: {BODY}\n"
            f"tolerance_cold_vs_warm_ms: {a.tol_cold_warm_ms}\n"
            f"tolerance_warm_vs_memory_ms: {a.tol_warm_mem_ms}\n"
            f"tolerance_cold_vs_memory_ms: {a.tol_cold_mem_ms}\n")
    for line in fixed_facts():
        f.write(line + "\n")

request_ids = set()  # every request id we got back, to match against the logs

with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, fields)
    w.writeheader()

    def record(run, mem, it, kind, seq):
        """Send one request and write its row immediately."""
        status, ms, meta = hit()
        rid = meta.get("request_id")
        if rid:
            request_ids.add(rid)
        w.writerow({
            "run": run, "arm_mb": mem, "iter": it, "kind": kind, "seq": seq,
            "status": status, "client_ms": round(ms, 2),
            "server_cold": meta.get("cold"),
            "init_ms": meta.get("init_ms"),
            "handler_ms": meta.get("handler_ms"),
            "request_id": rid,
            "utc": datetime.now(timezone.utc).isoformat()})

    for run in range(1, a.runs + 1):
        order = arms[:]
        random.shuffle(order)  # random arm order each run, so time drift isn't tied to one arm
        for mem in order:
            for it in range(1, a.cold + 1):
                configure(mem)  # kills every warm container
                record(run, mem, it, "cold", 0)  # first request after reset is always cold
                # The warm requests ride on the container the LAST cold start
                # just created, sent one after another with no pause.
                if it == a.cold:
                    for seq in range(1, a.warm + 1):
                        record(run, mem, it, "warm", seq)
                f.flush()  # a crash loses nothing already completed
            print(f"run {run}, {mem} MB done")

    # ---- optional: natural cold starts after real idle time ----
    # One priming request creates the container, then each later request
    # follows a long idle gap. Lambda decides when to recycle an idle
    # container, so server_cold tells which requests were really cold.
    if a.natural > 0:
        order = arms[:]
        random.shuffle(order)
        for mem in order:
            configure(mem)
            record(0, mem, 0, "natural_prime", 0)
            for k in range(1, a.natural + 1):
                time.sleep(a.natural_gap_min * 60)
                record(0, mem, k, "natural", k)
                f.flush()
            print(f"natural phase, {mem} MB done")
print("saved", a.out)

t_end_ms = int(time.time() * 1000)
with open(setup_path, "a") as f:
    f.write(f"finished_utc: {datetime.now(timezone.utc).isoformat()}\n")

# ---- second pass: Lambda's own numbers from CloudWatch Logs ----
# Lambda's REPORT line has the true Init Duration and the billed duration
# used for the cost estimate.
if not request_ids:
    print("No request_id in responses, so the REPORT logs cannot be matched. "
          "Check that app.py returns request_id in meta, or that requests "
          "succeeded.")
else:
    print("Fetching Lambda REPORT lines from CloudWatch Logs...")
    try:
        reports = fetch_reports(request_ids, t_start_ms - 60_000,
                                t_end_ms + 120_000)
        rep_path = os.path.join(os.path.dirname(a.out) or ".",
                                "lambda_reports.csv")
        rep_fields = ["request_id", "init_duration_ms", "duration_ms",
                      "billed_ms", "mem_size_mb", "max_mem_used_mb"]
        with open(rep_path, "w", newline="") as rf:
            rw = csv.DictWriter(rf, rep_fields)
            rw.writeheader()
            for rid in sorted(reports):
                rw.writerow(reports[rid])
        print(f"saved {rep_path} ({len(reports)} of {len(request_ids)} requests)")
    except (ClientError, BotoCoreError) as e:
        # results.csv is already saved, so this failure loses nothing
        print(f"Could not read CloudWatch Logs ({e}). results.csv is saved; "
              "the role may lack logs:FilterLogEvents. You can still use "
              "client_ms, but not Init Duration or the cost estimate.")

# ---- last step: table + chart from everything saved above ----
summarize(a.out)