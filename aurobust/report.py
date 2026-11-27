# AuRobust: CSV tables and the HTML report card
# Prepared by Olcay Palta
"""Report card: summary CSVs plus a static, self-contained HTML page with tables and figures."""
from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from . import metrics as Me

STYLE = """
body{font-family:'Segoe UI',Helvetica,Arial,sans-serif;color:#222;background:#fff;margin:0;padding:28px 40px;
max-width:1180px}
h1{font-size:24px;margin:0 0 4px 0;font-weight:600}
h2{font-size:17px;margin:30px 0 8px 0;font-weight:600;border-bottom:1px solid #bbb;padding-bottom:4px}
p.meta{color:#555;font-size:13px;margin:2px 0}
table{border-collapse:collapse;font-size:12.5px;margin:6px 0 4px 0}
th,td{border:1px solid #d0d0d0;padding:4px 8px;text-align:right;white-space:nowrap}
th{background:#efefef;font-weight:600}
td.l,th.l{text-align:left}
tr.ref td{background:#f7f7f2}
.note{color:#555;font-size:12px;max-width:980px}
img{max-width:100%;border:1px solid #e2e2e2;margin:6px 0}
.ci{color:#666;font-size:11px}
.badge{display:inline-block;border:1px solid #888;border-radius:3px;padding:0 5px;font-size:11px;color:#444}
"""


def _fig_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode()


def _pm(m, s, pct=True, nd=1):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return "n/a"
    f = 100 if pct else 1
    s = 0.0 if s is None or (isinstance(s, float) and np.isnan(s)) else s
    return f"{m * f:.{nd}f} &plusmn; {s * f:.{nd}f}"


def _style_axes(ax):
    ax.grid(True, color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def plot_family_curves(curves: pd.DataFrame, title: str = "", models: Optional[Sequence[str]] = None):
    """Accuracy vs severity per family. ``models`` fixes the colour order (default: order in ``curves``)."""
    import matplotlib.pyplot as plt

    fams = list(dict.fromkeys(curves.family))
    models = list(models or dict.fromkeys(curves.model))
    fig, axes = plt.subplots(1, len(fams), figsize=(2.9 * len(fams), 2.9), sharey=True)
    axes = np.atleast_1d(axes)
    cols = plt.get_cmap("tab10").colors
    markers = "osD^vP*X"
    for ax, fam in zip(axes, fams):
        for k, m in enumerate(models):
            d = curves[(curves.family == fam) & (curves.model == m)].sort_values("severity")
            ax.errorbar(d.severity, d["mean"] * 100, yerr=d["std"].fillna(0) * 100, color=cols[k % 10],
                        marker=markers[k % len(markers)], ms=4, lw=1.4, capsize=2, label=m)
        ax.set_title(fam, fontsize=10)
        ax.set_xticks(range(0, 6))
        ax.set_xlabel("severity (0 = clean)", fontsize=9)
        _style_axes(ax)
    axes[0].set_ylabel("accuracy (%)", fontsize=9)
    axes[-1].legend(fontsize=7.5, frameon=False, loc="lower left")
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def plot_ce_heatmap(ce: pd.DataFrame, order=None, title: str = "", vrange: Optional[tuple] = None, ax=None,
                    colorbar: bool = True, drop_models: Sequence[str] = ()):
    """CE heat map (models x corruptions). ``vrange`` = (vmin, vmax) in % fixes the colour scale,
    e.g. to share it between experiments; ``drop_models`` hides rows (e.g. the reference)."""
    import matplotlib.pyplot as plt

    piv = ce.pivot_table(index="model", columns="corruption", values="CE", sort=False)
    piv = piv.loc[[m for m in piv.index if m not in set(drop_models)]]
    if order is not None:
        piv = piv[[c for c in order if c in piv.columns]]
    if ax is None:
        fig, ax = plt.subplots(figsize=(0.62 * piv.shape[1] + 2.5, 0.48 * piv.shape[0] + 1.6))
    else:
        fig = ax.figure
    v = piv.values * 100
    vmin, vmax = vrange if vrange else (np.nanmin(v) * 0.9, np.nanmax(v) * 1.05)
    im = ax.imshow(v, cmap="magma_r", aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels(piv.columns, rotation=55, ha="right", fontsize=8)
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels(piv.index, fontsize=8.5)
    thr = vmin + 0.55 * (vmax - vmin)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            ax.text(j, i, f"{v[i, j]:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if v[i, j] > thr else "black")
    if colorbar:
        cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        cb.set_label("CE (%)", fontsize=8)
    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig._aurobust_im = im
    return fig


def _config(d: Path) -> dict:
    cfgs = sorted(d.glob("config_*.yaml"))
    if not cfgs:
        return {}
    import yaml

    return yaml.safe_load(cfgs[-1].read_text(encoding="utf-8")) or {}


def _reference_from_configs(d: Path) -> Optional[str]:
    return _config(d).get("reference_model")


def build_tables(df: pd.DataFrame, reference: str, rel_floor: float = Me.REL_FLOOR) -> dict:
    return dict(summary=Me.summary(df, reference, rel_floor), family_mce=Me.family_mce(df, reference, rel_floor),
                ce_table=Me.ce_table(df, reference, rel_floor), accuracy_table=Me.accuracy_table(df),
                family_curves=Me.family_curves(df))


def _canonical(df: pd.DataFrame, d: Path) -> tuple:
    """Insert the canonical reference for the run's dataset; returns (df, reference name, note)."""
    from .references import load_reference

    ds = (_config(d).get("dataset") or {})
    ref, meta = load_reference(ds.get("type", ""))
    note = (f"canonical reference {meta['model']} ({meta['model_id']}, aurobust {meta['aurobust_version']}, "
            f"{meta['dataset']['n_clips']} clips)")
    want = meta["dataset"]
    mism = [k for k in ("subset", "subset_seed") if ds.get(k) != want.get(k)]
    n_run = int(df[df.corruption == "clean"].n.iloc[0])
    if n_run != want["n_clips"]:
        mism.append(f"n_clips {n_run} != {want['n_clips']}")
    if mism:
        note += f"; WARNING: clip set differs from the canonical one ({', '.join(map(str, mism))}), CE is not comparable"
    if meta["model"] in set(df.model):
        return df, meta["model"], note + " (also present in this run; the run's own rows are used)"
    ref = ref.assign(model="canonical:" + meta["model"])
    for c in df.columns:
        if c not in ref.columns:
            ref[c] = np.nan
    return pd.concat([df, ref[df.columns]], ignore_index=True), "canonical:" + meta["model"], note


def _ci(ci: Optional[pd.DataFrame], model: str, metric: str, basic: bool = False) -> str:
    if ci is None:
        return ""
    r = ci[(ci.model == model) & (ci.metric == metric)]
    if r.empty or (bool(r.reference.iloc[0]) and metric.startswith(("mCE", "rel_mCE", "CE_"))):
        return ""
    lo, hi = (r.lo_basic.iloc[0], r.hi_basic.iloc[0]) if basic else (r.lo.iloc[0], r.hi.iloc[0])
    if not np.isfinite(lo):
        return ""
    return f"<br><span class='ci'>[{lo * 100:.1f}, {hi * 100:.1f}]</span>"


def report(results_dir: str | Path, reference: Optional[str] = None, title: Optional[str] = None,
           bootstrap: int = 1000, boot_seed: int = 0, rel_floor: float = Me.REL_FLOOR,
           out_dir: Optional[str | Path] = None, exclude_labels: Optional[Sequence[str]] = None,
           heat_range: Optional[tuple] = None, boot_unit: str = "auto") -> Path:
    """Write ``report_*.csv`` and ``report.html`` for a results directory.

    ``reference='canonical'`` uses the packaged reference of the run's dataset.
    ``bootstrap`` = number of paired clip-bootstrap replicates (0 = off; needs predictions.csv).
    ``exclude_labels`` drops clips of these classes (e.g. ``['_unknown_']``) and recomputes all
    metrics from predictions.csv. ``out_dir`` writes the outputs elsewhere (default: in place).
    ``boot_unit='auto'`` resamples speakers (Speech Commands) or source recordings (ESC-50) when
    ``dataset_items.csv`` file names show them (:func:`aurobust.bootstrap.infer_groups`), else clips;
    ``'clip'`` always resamples clips.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from . import bootstrap as Bo

    d = Path(results_dir)
    o = Path(out_dir) if out_dir else d
    o.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(d / "metrics.csv")
    df = df.drop_duplicates(["model", "corruption", "severity", "seed"], keep="last")
    pred = pd.read_csv(d / "predictions.csv") if (d / "predictions.csv").exists() else None
    notes = []
    clips = None
    if exclude_labels:
        if pred is None:
            raise FileNotFoundError("exclude_labels needs predictions.csv")
        lab = pd.read_csv(d / "dataset_items.csv").set_index("idx").label
        clips = lab[~lab.isin(list(exclude_labels))].index.to_numpy()
        df = Bo.metrics_from_predictions(pred, df, clips)
        notes.append(f"clips with label in {list(exclude_labels)} excluded ({len(lab) - len(clips)} of {len(lab)}); "
                     "metrics recomputed from predictions.csv (ECE from confidences rounded to 5 decimals)")
    if reference == "canonical":
        df, reference, note = _canonical(df, d)
        notes.append(note)
    reference = reference or _reference_from_configs(d) or df.model.iloc[0]
    T = build_tables(df, reference, rel_floor)
    ci = None
    if bootstrap and pred is not None and reference in set(pred.model):
        groups, unit = None, "clip"
        if boot_unit == "auto" and (d / "dataset_items.csv").exists():
            items = pd.read_csv(d / "dataset_items.csv")
            g, unit = Bo.infer_groups(items.file)
            groups = None if g is None else pd.Series(g, index=items.idx.to_numpy())
        res = Bo.bootstrap(pred, df[df.model.isin(set(pred.model))], reference, B=int(bootstrap), seed=boot_seed,
                           rel_floor=rel_floor, clips=clips, groups=groups)
        ci = res["ci"]
        T["bootstrap_ci"] = ci
        T["bootstrap_diff"] = res["diff"]
        T["rel_defined"] = res["rel_defined"]
        unit_txt = "clip" if groups is None else f"{unit}-level ({res['n_groups']} {unit} groups)"
        notes.append(f"95% intervals: paired {unit_txt} bootstrap, B={res['B']}, seed {res['seed']}, {res['n_clips']} clips; "
                     f"{len(res['filled'])} deterministic (corruption, severity, seed) conditions reuse the first-seed "
                     "predictions, as the benchmark does")
    elif bootstrap and pred is not None:
        notes.append("no bootstrap intervals: the reference model has no per-clip predictions in this run")
    for k, t in T.items():
        t.to_csv(o / f"report_{k}.csv", index=False)
    sev = pd.read_csv(d / "severity_table.csv") if (d / "severity_table.csv").exists() else None
    order = list(dict.fromkeys(df[df.corruption != "clean"].corruption))
    f1 = plot_family_curves(T["family_curves"], models=list(dict.fromkeys(df.model)))
    f2 = plot_ce_heatmap(T["ce_table"], order, vrange=heat_range)
    imgs = [_fig_b64(f1), _fig_b64(f2)]
    plt.close("all")

    env = sorted(d.glob("environment_*.json"))
    envj = json.loads(env[-1].read_text(encoding="utf-8")) if env else {}
    n = int(df[df.corruption == "clean"].n.iloc[0])
    seeds = sorted(df[df.corruption != "clean"].seed.unique())
    rt = pd.read_csv(d / "runtime.csv") if (d / "runtime.csv").exists() else None

    s = T["summary"]
    h = [f"<!doctype html><html><head><meta charset='utf-8'><title>AuRobust report</title><style>{STYLE}</style>"
         "</head><body>"]
    h.append(f"<h1>{html.escape(title or 'AuRobust robustness report: ' + d.name)}</h1>")
    h.append(f"<p class='meta'>{n} clips &middot; {len(order)} corruptions &times; "
             f"{df[df.corruption != 'clean'].severity.nunique()} severities &times; {len(seeds)} seeds "
             f"&middot; reference model for CE: <b>{html.escape(reference)}</b></p>")
    if envj:
        pk = envj.get("packages", {})
        h.append(f"<p class='meta'>aurobust {pk.get('aurobust')} &middot; torch {pk.get('torch')} &middot; "
                 f"transformers {pk.get('transformers')} &middot; {html.escape(envj.get('platform', ''))} &middot; "
                 f"generated {envj.get('time')}</p>")
    for nt in notes:
        h.append(f"<p class='meta'>{html.escape(nt)}</p>")
    cols = [("corrupt_acc", "corrupted acc"), ("corrupt_err", "mean corruption error"), ("gap", "gap"),
            ("mCE", "mCE"), ("rel_mCE", "rel. mCE"), ("rel_mCE_median", "rel. mCE (median)"),
            ("mCE_core", "mCE core"), ("mCE_held_out", "mCE held-out")]
    h.append("<h2>Report card</h2><table><tr><th class='l'>model</th><th>clean acc</th>" +
             "".join(f"<th>{lab}</th>" for _, lab in cols) + "<th>ECE clean</th><th>ECE corrupted</th><th>conf. &minus; acc. clean</th>"
             "<th>conf. &minus; acc. corrupted</th></tr>")
    for _, r in s.iterrows():
        cls = " class='ref'" if r.reference else ""
        cells = [f"{r.clean_acc * 100:.1f}{_ci(ci, r.model, 'clean_acc')}"]
        for k, _ in cols:
            v = r[k]
            if r.reference and k.startswith(("mCE", "rel_mCE")):
                cells.append("100 (ref)")
            else:
                cells.append(("n/a" if not np.isfinite(v) else f"{v * 100:.1f}") + _ci(ci, r.model, k))
        cells.append(f"{r.clean_ece * 100:.1f}{_ci(ci, r.model, 'clean_ece')}")
        cells.append(f"{r.corrupt_ece * 100:.1f}{_ci(ci, r.model, 'corrupt_ece')}")
        for k in ("clean_sgap", "corrupt_sgap"):
            v = r.get(k, np.nan)
            cells.append(("n/a" if not np.isfinite(v) else f"{v * 100:+.1f}") + _ci(ci, r.model, k, basic=True))
        h.append(f"<tr{cls}><td class='l'>{html.escape(r.model)}{' <span class=badge>ref</span>' if r.reference else ''}"
                 "</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    nund = int(s.n_rel_undefined.max()) if len(s) else 0
    h.append("</table><p class='note'>All values in %. Point estimate over the whole test set (mean over corruption "
             "seeds); brackets: 95% paired bootstrap percentile interval (basic interval for the confidence - accuracy columns; resampling unit in the note above). ECE is biased upwards under resampling, so its interval can sit above the point estimate; compare models by the paired ECE differences in report_bootstrap_diff.csv. Confidence - accuracy is the signed calibration gap per condition, averaged like ECE: positive = overconfident. "
             "CE and mCE follow Hendrycks &amp; Dietterich (2019): errors summed over severities 1-5 and divided "
             "by the reference model's; relative mCE subtracts each model's clean error first and uses only "
             f"corruptions on which the reference loses at least {rel_floor * 100:g} accuracy point(s) on average "
             f"({nund} corruption(s) undefined here). Core families are meant for tuning, held-out families for "
             "reporting.</p>")
    h.append("<table><tr><th class='l'>model</th><th>corrupted acc</th><th>mCE</th><th>rel. mCE</th>"
             "<th>ECE corrupted</th></tr>")
    for _, r in s.iterrows():
        h.append(f"<tr><td class='l'>{html.escape(r.model)}</td><td>{r.corrupt_acc_std * 100:.2f}</td>"
                 f"<td>{r.mCE_std * 100:.2f}</td><td>{r.rel_mCE_std * 100:.2f}</td>"
                 f"<td>{r.corrupt_ece_std * 100:.2f}</td></tr>")
    h.append("</table><p class='note'>Corruption-seed std (std over the corruption seeds of the whole-set "
             "value; deterministic corruptions contribute 0). This is not a sampling interval.</p>")
    h.append(f"<h2>Accuracy vs severity by family</h2><img src='data:image/png;base64,{imgs[0]}'>")
    h.append(f"<h2>Corruption error (CE) per corruption</h2><img src='data:image/png;base64,{imgs[1]}'>")

    fm = T["family_mce"]
    fams = list(dict.fromkeys(fm.family))
    h.append("<h2>mCE by family</h2><table><tr><th class='l'>model</th>" +
             "".join(f"<th>{html.escape(f)}<br><span style='font-weight:400;color:#666'>"
                     f"{fm[fm.family == f].split.iloc[0]}</span></th>" for f in fams) + "</tr>")
    for m in dict.fromkeys(fm.model):
        cells = "".join(f"<td>{_pm(*fm[(fm.model == m) & (fm.family == f)][['mCE', 'mCE_std']].iloc[0])}</td>"
                        for f in fams)
        h.append(f"<tr><td class='l'>{html.escape(m)}</td>{cells}</tr>")
    h.append("</table>")

    acc = T["accuracy_table"]
    h.append("<h2>Accuracy per corruption and severity</h2>")
    for m in dict.fromkeys(acc.model):
        a = acc[(acc.model == m) & (acc.corruption != "clean")]
        clean = acc[(acc.model == m) & (acc.corruption == "clean")].acc.iloc[0]
        h.append(f"<p class='meta'><b>{html.escape(m)}</b> (clean {clean * 100:.1f})</p><table><tr>"
                 "<th class='l'>family</th><th class='l'>corruption</th>"
                 + "".join(f"<th>s{k}</th>" for k in range(1, 6)) + "</tr>")
        for c in order:
            row = a[a.corruption == c].sort_values("severity")
            if row.empty:
                continue
            h.append(f"<tr><td class='l'>{row.family.iloc[0]}</td><td class='l'>{c}</td>" +
                     "".join(f"<td>{_pm(v, sd)}</td>" for v, sd in zip(row.acc, row.acc_std)) + "</tr>")
        h.append("</table>")
    if sev is not None:
        h.append("<h2>Severity parameters</h2><table><tr><th class='l'>split</th><th class='l'>family</th>"
                 "<th class='l'>corruption</th><th class='l'>parameter</th>" +
                 "".join(f"<th>s{k}</th>" for k in range(1, 6)) + "<th class='l'>unit</th></tr>")
        for c in order:
            r = sev[sev.corruption == c].sort_values("severity")
            if r.empty:
                continue
            h.append(f"<tr><td class='l'>{r.split.iloc[0] if 'split' in r else ''}</td><td class='l'>{r.family.iloc[0]}"
                     f"</td><td class='l'>{c}</td><td class='l'>{html.escape(str(r.parameter.iloc[0]))}</td>" +
                     "".join(f"<td>{html.escape(str(v))}</td>" for v in r.value) +
                     f"<td class='l'>{html.escape(str(r.unit.iloc[0]))}</td></tr>")
        h.append("</table>")
    if rt is not None:
        tot = rt.groupby(["step", "model"], dropna=False).seconds.sum().reset_index()
        h.append("<h2>Runtime</h2><table><tr><th class='l'>step</th><th class='l'>model</th><th>seconds</th></tr>")
        for _, r in tot.iterrows():
            h.append(f"<tr><td class='l'>{r.step}</td><td class='l'>{'' if pd.isna(r.model) else html.escape(str(r.model))}"
                     f"</td><td>{r.seconds:.0f}</td></tr>")
        h.append("</table>")
    h.append("</body></html>")
    out = o / "report.html"
    out.write_text("\n".join(h), encoding="utf-8")
    return out
