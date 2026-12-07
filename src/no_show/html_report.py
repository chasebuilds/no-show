"""Self-contained HTML report: no CDN, no external assets, inline SVG charts."""

from __future__ import annotations

from collections.abc import Callable
from html import escape

from no_show import __version__
from no_show import fairness as fr
from no_show.analysis import Analysis
from no_show.evaluate import coefficients
from no_show.quality import RULES
from no_show.rates import DIMENSIONS, Row
from no_show.reports import (
    CAL_HEADERS,
    CLINIC_HEADERS,
    EXPOSURE_HEADERS,
    GROUP_HEADERS,
    NOTE,
    RATE_HEADERS,
    cal_lines,
    clinic_plan_line,
    exposure_line,
    group_line,
    rate_line,
)
from no_show.stats import CalBin
from no_show.util import num, pct

CSS = """
:root{--ink:#2b1d16;--muted:#6f5648;--panel:rgba(255,250,244,.58);--edge:rgba(255,255,255,.7);
--shadow:0 10px 40px rgba(120,60,20,.18);--accent:#c2551f;--accent2:#e08a2c;--ok:#4f8a4b;
--warn:#c98a12;--bad:#b8322a;--track:rgba(80,40,20,.12);--pill:rgba(255,255,255,.55);
--pill-on:#2b1d16;--pill-on-ink:#fff7ef;
--bg:radial-gradient(1200px 700px at 8% 0%,#ffd3a8 0,transparent 60%),
radial-gradient(900px 600px at 95% 10%,#ffb3a1 0,transparent 55%),
radial-gradient(1000px 800px at 60% 100%,#ffe2a6 0,transparent 60%),
radial-gradient(700px 500px at 0% 90%,#f7b7c8 0,transparent 55%),#fbe9da}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--ink:#f6e8dc;--muted:#c9ab98;
--panel:rgba(40,24,22,.55);--edge:rgba(255,220,190,.14);--shadow:0 10px 40px rgba(0,0,0,.45);
--accent:#ff9a5c;--accent2:#ffc36b;--ok:#8fd28a;--warn:#ffcf5c;--bad:#ff7a6e;
--track:rgba(255,230,210,.12);--pill:rgba(255,235,220,.08);--pill-on:#ffe3cc;--pill-on-ink:#2b1d16;
--bg:radial-gradient(1200px 700px at 8% 0%,#5a2a1c 0,transparent 60%),
radial-gradient(900px 600px at 95% 10%,#4a1f33 0,transparent 55%),
radial-gradient(1000px 800px at 60% 100%,#55361a 0,transparent 60%),#1d1210}}
:root[data-theme=dark]{--ink:#f6e8dc;--muted:#c9ab98;--panel:rgba(40,24,22,.55);
--edge:rgba(255,220,190,.14);--shadow:0 10px 40px rgba(0,0,0,.45);--accent:#ff9a5c;
--accent2:#ffc36b;--ok:#8fd28a;--warn:#ffcf5c;--bad:#ff7a6e;--track:rgba(255,230,210,.12);
--pill:rgba(255,235,220,.08);--pill-on:#ffe3cc;--pill-on-ink:#2b1d16;
--bg:radial-gradient(1200px 700px at 8% 0%,#5a2a1c 0,transparent 60%),
radial-gradient(900px 600px at 95% 10%,#4a1f33 0,transparent 55%),
radial-gradient(1000px 800px at 60% 100%,#55361a 0,transparent 60%),#1d1210}
*{box-sizing:border-box}
html{background:var(--bg);background-attachment:fixed;min-height:100%}
body{margin:0;min-height:100vh;color:var(--ink);background:transparent;
font:15px/1.5 "Segoe UI",system-ui,-apple-system,Roboto,sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:24px 16px 48px}
header{display:flex;flex-wrap:wrap;gap:12px 24px;align-items:center;justify-content:space-between;
margin-bottom:18px}
h1{font-size:26px;margin:0;letter-spacing:-.01em}
h2{font-size:18px;margin:0 0 12px}
.sub{color:var(--muted);font-size:13px}
nav{display:flex;flex-wrap:wrap;gap:6px;padding:6px;border-radius:999px;background:var(--panel);
border:1px solid var(--edge);backdrop-filter:blur(16px) saturate(140%);
-webkit-backdrop-filter:blur(16px) saturate(140%);box-shadow:var(--shadow)}
nav a,nav button{border:0;font:inherit;font-size:13px;padding:6px 14px;border-radius:999px;
color:var(--ink);background:transparent;text-decoration:none;cursor:pointer}
nav a.on{background:var(--pill-on);color:var(--pill-on-ink)}
.panel{background:var(--panel);border:1px solid var(--edge);border-radius:22px;padding:20px;
margin-bottom:18px;backdrop-filter:blur(18px) saturate(140%);
-webkit-backdrop-filter:blur(18px) saturate(140%);box-shadow:var(--shadow)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:12px}
.tile{padding:14px 16px;border-radius:18px;background:var(--pill);border:1px solid var(--edge)}
.tile .k{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}
.tile .v{font-size:22px;font-weight:650;margin-top:2px;font-variant-numeric:tabular-nums}
.tile.hi .v{color:var(--accent)}
.scroll{overflow-x:auto}.chart>svg{display:block;min-width:560px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:7px 8px;text-align:left;border-bottom:1px solid var(--track);vertical-align:top}
th{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}
td.id{white-space:nowrap}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.sev{display:inline-block;padding:1px 9px;border-radius:999px;font-size:11px;font-weight:600;
color:#fff}
.sev.error{background:var(--bad)}.sev.warning{background:var(--warn);color:#2b1d16}
.sig-above{color:var(--bad);font-weight:600}.sig-below{color:var(--ok);font-weight:600}
.note{color:var(--muted);font-size:13px;margin:0 0 10px}
.mono{font-family:Consolas,"Cascadia Mono",ui-monospace,monospace;font-size:12px}
.detail{color:var(--muted);font-size:12px}
.filters{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px}
.filters button{border:1px solid var(--edge);background:var(--pill);color:var(--ink);
border-radius:999px;padding:4px 12px;font:inherit;font-size:12px;cursor:pointer}
.filters button.on{background:var(--pill-on);color:var(--pill-on-ink)}
svg text{fill:var(--ink);font:12px "Segoe UI",system-ui,sans-serif}
svg .muted{fill:var(--muted)}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:12px;color:var(--muted);margin-top:8px}
.sw{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:5px;
vertical-align:-1px}
footer{color:var(--muted);font-size:12px;text-align:center;margin-top:24px}
@media (max-width:640px){h1{font-size:21px}.tile .v{font-size:20px}}
.line{fill:none;stroke:var(--accent);stroke-width:1.8}
.lim{fill:none;stroke:var(--bad);stroke-width:1.3;stroke-dasharray:5 3}
.ctr{stroke:var(--muted);stroke-width:1.2}
.axis{stroke:var(--track);stroke-width:1}
.band{fill:var(--accent2);opacity:.12}
.dot{fill:var(--accent)}.dot.sig{fill:var(--bad)}
.ci{stroke:var(--muted);stroke-width:2}
.ref{stroke:var(--bad);stroke-width:1;stroke-dasharray:4 3}
.chartbox{margin-bottom:14px}
.chartbox h3{font-size:14px;margin:0 0 4px}
.p0{fill:var(--accent)}.p1{fill:var(--accent2)}.p2{fill:var(--ok)}.p3{fill:var(--warn)}
.p4{fill:var(--muted)}.p5{fill:var(--bad)}
.dia{stroke:var(--muted);stroke-width:1.2;stroke-dasharray:5 3}
.bar-b{fill:var(--muted);opacity:.55}.bar-c{fill:var(--accent)}.bar-up{fill:var(--accent)}
.bar-down{fill:var(--ok)}.bar-tot{fill:var(--muted)}
.shade-b{fill:var(--muted);opacity:.14}.shade-c{fill:var(--accent2);opacity:.16}
"""

JS = """
(function(){
var p=new URLSearchParams(location.search),t=p.get('theme');
if(t==='dark'||t==='light'){document.documentElement.setAttribute('data-theme',t);}
var tabs=['overview','rates','model','overbooking','fairness','flags'];
function show(id){if(tabs.indexOf(id)<0)id='overview';
tabs.forEach(function(x){var s=document.getElementById(x);if(s)s.hidden=(x!==id);
var a=document.querySelector('nav a[href="#'+x+'"]');if(a)a.classList.toggle('on',x===id);});}
window.addEventListener('hashchange',function(){show(location.hash.slice(1));});
show(location.hash.slice(1));window.scrollTo(0,0);
setTimeout(function(){window.scrollTo(0,0);},0);
document.getElementById('theme').addEventListener('click',function(){
var r=document.documentElement,d=r.getAttribute('data-theme');
var dark=d?d==='dark':matchMedia('(prefers-color-scheme: dark)').matches;
r.setAttribute('data-theme',dark?'light':'dark');});
function wire(box,table,attr){document.querySelectorAll(box+' button').forEach(function(b){
b.addEventListener('click',function(){var r=b.getAttribute('data-k');
document.querySelectorAll(box+' button').forEach(function(x){x.classList.toggle('on',x===b);});
document.querySelectorAll(table+' tbody tr').forEach(function(tr){
tr.hidden=!(r==='all'||tr.getAttribute(attr)===r);});});});}
wire('#rfilter','#flagtable','data-rule');
})();
"""


PCT = Callable[[float], str]


def _pct(v: float) -> str:
    return f"{100 * v:.1f}%"


def _e(v: object) -> str:
    return escape(str(v), quote=True)


def _tile(k: str, v: str, hi: bool = False) -> str:
    return (f'<div class="tile{" hi" if hi else ""}"><div class="k">{_e(k)}</div>'
            f'<div class="v">{_e(v)}</div></div>')


def _rows(cells: list[list[str]], left: int = 1) -> str:
    return "".join("<tr>" + "".join(
        f'<td class="{"" if i < left else "n"}">{_e(c)}</td>' for i, c in enumerate(r)) + "</tr>"
        for r in cells)


def _table(headers: list[str], cells: list[list[str]], left: int = 1) -> str:
    head = "".join(f'<th scope="col" class="{"" if i < left else "n"}">{_e(h)}</th>'
                   for i, h in enumerate(headers))
    return (f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
            f"<tbody>{_rows(cells, left)}</tbody></table></div>")


def _tiles(an: Analysis) -> str:
    t, o, m = an.totals, an.overall, an.model
    items = [
        ("Appointments counted", f"{t['counted']:,}", False),
        ("No-show rate", pct(o.rate), True),
        ("Cancelled (not counted)", f"{t['cancelled']:,}", False),
        ("Patients", f"{t['patients']:,}", False),
        ("Model AUC (test)", num(m.auc_test, 3) if m else "-", True),
        ("Brier (test)", num(m.brier_test, 4) if m else "-", False),
        ("Extra bookings planned", f"{an.plan_total.extra:,}" if an.plan_total else "-", True),
        ("Idle slots, now to plan",
         f"{an.plan_total.idle0:,.0f} to {an.plan_total.idle:,.0f}" if an.plan_total else "-",
         False),
        ("Flags", f"{t['flags']:,}", False),
    ]
    return "".join(_tile(k, v, hi) for k, v, hi in items)


def line_chart(points: list[tuple[str, float]], aria: str, unit: str, nd: int = 1) -> str:
    """A line over labelled points (values in percent). The axis does not start at zero."""
    if not points:
        return '<p class="note">No data.</p>'
    w, h, left, right, top, bottom = 1080, 250, 56, 16, 26, 34
    pw, ph = w - left - right, h - top - bottom
    lo, hi = min(v for _, v in points), max(v for _, v in points)
    pad = (hi - lo) * 0.15 or abs(hi) * 0.05 or 1.0
    ymin, ymax = lo - pad, hi + pad
    n = len(points)

    def x(i: int) -> float:
        return left + (pw * i / (n - 1) if n > 1 else pw / 2)

    def y(v: float) -> float:
        return top + ph * (1 - (v - ymin) / (ymax - ymin))

    parts = [f'<div class="scroll chart"><svg viewBox="0 0 {w} {h}" width="100%" '
             f'role="img" aria-label="{_e(aria)}" xmlns="http://www.w3.org/2000/svg">']
    for k in range(5):
        v = ymin + (ymax - ymin) * k / 4
        parts.append(f'<line class="axis" x1="{left}" x2="{w - right}" y1="{y(v):.1f}" '
                     f'y2="{y(v):.1f}"/><text class="muted" x="{left - 6}" y="{y(v) + 4:.1f}" '
                     f'text-anchor="end">{v:,.{nd}f}</text>')
    step = max(1, n // 8)
    for i in range(0, n, step):
        parts.append(f'<text class="muted" x="{x(i):.1f}" y="{h - 14}" text-anchor="middle">'
                     f'{_e(points[i][0][2:])}</text>')
    path = "M" + " L".join(f"{x(i):.1f},{y(v):.1f}" for i, (_, v) in enumerate(points))
    parts.append(f'<path class="line" d="{path}"/>')
    for i, (lab, v) in enumerate(points):
        parts.append(f'<circle class="dot" cx="{x(i):.1f}" cy="{y(v):.1f}" r="2.8">'
                     f"<title>{_e(lab)}: {v:,.{nd}f}</title></circle>")
    parts.append(f'<text class="muted" x="{left}" y="12">{_e(unit)} (axis does not start at '
                 "zero)</text></svg></div>")
    return "".join(parts)


def hbars(rows: list[tuple[str, float, float | None]], aria: str,
          fmt: PCT = _pct, names: tuple[str, str] = ("first", "second"),
          sep: str = " / ") -> str:
    """Horizontal bars; a second value draws a paired bar. The axis starts at zero."""
    if not rows:
        return '<p class="note">No data.</p>'
    paired = any(r[2] is not None for r in rows)
    left, plot_w, bh = 170, 760, 34 if paired else 22
    width, height = left + plot_w + 110, 8 + bh * len(rows)
    top = max([v for _, v, _ in rows] + [v2 or 0.0 for _, _, v2 in rows] + [1e-9])

    def wd(v: float) -> float:
        return max(1.0, plot_w * max(v, 0.0) / top)

    parts = [f'<div class="scroll chart"><svg viewBox="0 0 {width} {height}" width="100%" '
             'role="img" '
             f'aria-label="{_e(aria)}" xmlns="http://www.w3.org/2000/svg">']
    for i, (label, v, v2) in enumerate(rows):
        yy = 4 + i * bh
        parts.append(f'<text x="{left - 8}" y="{yy + bh / 2 + 3:.1f}" text-anchor="end">'
                     f"{_e(label)}</text>")
        if v2 is None:
            parts.append(f'<rect class="bar-c" x="{left}" y="{yy + 3}" width="{wd(v):.1f}" '
                         f'height="{bh - 8}" rx="3"><title>{_e(label)}: {fmt(v)}</title></rect>'
                         f'<text class="muted" x="{left + wd(v) + 6:.1f}" '
                         f'y="{yy + bh / 2 + 3:.1f}">{fmt(v)}</text>')
        else:
            parts.append(f'<rect class="bar-b" x="{left}" y="{yy + 3}" width="{wd(v):.1f}" '
                         f'height="{bh / 2 - 3:.1f}" rx="3"><title>{_e(label)} {names[0]}: '
                         f"{fmt(v)}</title></rect>"
                         f'<rect class="bar-c" x="{left}" y="{yy + bh / 2:.1f}" '
                         f'width="{wd(v2):.1f}" height="{bh / 2 - 3:.1f}" rx="3"><title>'
                         f"{_e(label)} {names[1]}: {fmt(v2)}</title></rect>"
                         f'<text class="muted" x="{left + wd(max(v, v2)) + 6:.1f}" '
                         f'y="{yy + bh / 2 + 3:.1f}">{fmt(v)}{sep}{fmt(v2)}</text>')
    parts.append("</svg></div>")
    return "".join(parts)


def reliability(bins: list[CalBin]) -> str:
    """Reliability chart: mean predicted against observed no-show rate, one dot per bin."""
    if not bins:
        return '<p class="note">No data.</p>'
    w, h, left, top, bottom = 560, 360, 58, 20, 44
    pw, ph = w - left - 20, h - top - bottom
    top_v = max(max(b.mean_pred for b in bins), max(b.observed for b in bins)) * 1.08

    def x(v: float) -> float:
        return left + pw * v / top_v

    def y(v: float) -> float:
        return top + ph * (1 - v / top_v)

    parts = [f'<div class="scroll chart"><svg viewBox="0 0 {w} {h}" width="100%" '
             'style="max-width:640px" role="img" '
             'aria-label="Reliability chart: predicted against observed no-show rate" '
             'xmlns="http://www.w3.org/2000/svg">']
    for k in range(5):
        v = top_v * k / 4
        parts.append(f'<line class="axis" x1="{left}" x2="{w - 20}" y1="{y(v):.1f}" '
                     f'y2="{y(v):.1f}"/><text class="muted" x="{left - 6}" y="{y(v) + 4:.1f}" '
                     f'text-anchor="end">{100 * v:.0f}%</text>'
                     f'<text class="muted" x="{x(v):.1f}" y="{h - 24}" text-anchor="middle">'
                     f"{100 * v:.0f}%</text>")
    parts.append(f'<line class="dia" x1="{x(0):.1f}" y1="{y(0):.1f}" x2="{x(top_v):.1f}" '
                 f'y2="{y(top_v):.1f}"><title>perfect calibration</title></line>')
    path = "M" + " L".join(f"{x(b.mean_pred):.1f},{y(b.observed):.1f}" for b in bins)
    parts.append(f'<path class="line" d="{path}"/>')
    for b in bins:
        parts.append(f'<circle class="dot" cx="{x(b.mean_pred):.1f}" cy="{y(b.observed):.1f}" '
                     f'r="4"><title>bin {b.bin}: predicted {_pct(b.mean_pred)}, observed '
                     f"{_pct(b.observed)}, {b.n} appointments</title></circle>")
    parts.append(f'<text class="muted" x="{left + pw / 2:.1f}" y="{h - 6}" '
                 'text-anchor="middle">mean predicted no-show rate</text>'
                 f'<text class="muted" x="{left}" y="12">observed no-show rate '
                 "(dashed line: perfect calibration)</text></svg></div>")
    return "".join(parts)


def _rate_table(rows: list[Row], label: str) -> str:
    return _table([label, *RATE_HEADERS], [rate_line(r) for r in rows])


def _rate_chart(rows: list[Row], aria: str) -> str:
    return hbars([(r.key, r.rate or 0.0, None) for r in rows], aria)


def _monthly(an: Analysis) -> str:
    pts = [(r.key, 100 * (r.rate or 0.0)) for r in an.rates["month"]]
    return line_chart(pts, "No-show rate by month", "no-show rate, percent")


def _rates_tab(an: Analysis) -> str:
    out = []
    for dim in ("lead", "prior", "weekday", "hour", "visit-type", "payer", "clinic", "provider",
                "age-band", "language"):
        label = DIMENSIONS[dim][0]
        out.append(f'<div class="panel"><h2>No-show rate by {_e(label.lower())}</h2>'
                   f"{_rate_chart(an.rates[dim], 'No-show rate by ' + label.lower())}"
                   f"{_rate_table(an.rates[dim], label)}</div>")
    return "".join(out)


def _model_tab(an: Analysis) -> str:
    m = an.model
    if m is None:
        return ('<div class="panel"><h2>Model</h2><p class="note">Not available: the data '
                "cannot be split into a training and a test period.</p></div>")
    coef = sorted((c for c in coefficients(m) if c[2] is not None),
                  key=lambda c: -abs(c[1]))[:14]
    return (
        '<div class="panel"><h2>Logistic regression, fit by date</h2><p class="note">Fit on '
        f"{m.n_train:,} appointments before {m.split} and scored on {m.n_test:,} from "
        f"{m.split}. Features: weekday, hour band, lead time band, clinic, visit type and prior "
        "no-show history. Payer, age and language are left out on purpose and checked on the "
        "Fairness tab. No randomness: IRLS with a ridge penalty gives the same fit every run "
        f"({m.iterations} iterations).</p><div class=\"tiles\">"
        + _tile("AUC, test", num(m.auc_test, 3), True) + _tile("AUC, train", num(m.auc_train, 3))
        + _tile("Brier, test", num(m.brier_test, 4), True)
        + _tile("Brier, constant rate", num(m.brier_reference, 4))
        + _tile("Brier skill", pct(m.skill))
        + _tile("No-show rate, train / test", f"{pct(m.base_train)} / {pct(m.base_test)}")
        + "</div></div>"
        '<div class="panel"><h2>Reliability</h2><p class="note">Test appointments sorted by '
        "predicted risk and cut into ten equal-count bins. Dots on the dashed line mean the "
        f"predicted risk matches what happened.</p>{reliability(m.calibration)}"
        + _table(CAL_HEADERS, cal_lines(m)) + "</div>"
        '<div class="panel"><h2>Largest coefficients</h2><p class="note">Odds ratio against the '
        "most common level of the same feature.</p>"
        + _table(["Feature", "Coefficient", "Odds ratio"],
                 [[n, f"{b:+.3f}", num(o, 2)] for n, b, o in coef]) + "</div>")


def _overbook_tab(an: Analysis) -> str:
    if not an.plans or an.plan_total is None:
        return ('<div class="panel"><h2>Overbooking</h2><p class="note">Not available: no test '
                "sessions to plan.</p></div>")
    pol, tot = an.policy, an.plan_total
    cp = an.clinic_plans
    idle = [(c.clinic, c.idle0, c.idle) for c in cp]
    over = [(c.clinic, c.over0, c.over) for c in cp]
    return (
        f'<div class="panel"><h2>Overbooking plan, {tot.sessions:,} test sessions</h2>'
        '<p class="note">For each clinic session the simulator takes the predicted show '
        "probability of every booked patient and builds the exact Poisson-binomial "
        "distribution of arrivals (no Monte Carlo). It recommends the most extra bookings "
        f"(up to {pol.max_extra}) that keep the expected overflow at or under "
        f"{pol.overbook_threshold:g} patients for that session. Extra patients are assumed "
        "to show at their clinic's training-period rate. An extra booking first fills a slot "
        "left open (for example by a cancellation); only a session booked past its slot "
        "capacity is overbooked. Overflow patients are people who show up with no slot "
        "left.</p>"
        f'<div class="tiles">{_tile("Extra bookings", f"{tot.extra:,}", True)}'
        f'{_tile("Sessions with extra", f"{tot.sessions_with_extra:,} of {tot.sessions:,}")}'
        f'{_tile("Sessions past capacity", f"{tot.sessions_overbooked:,} of {tot.sessions:,}")}'
        f'{_tile("Idle slots now", f"{tot.idle0:,.0f}")}'
        f'{_tile("Idle slots, plan", f"{tot.idle:,.0f}", True)}'
        f'{_tile("Overflow now", num(tot.over0, 1))}'
        f'{_tile("Overflow, plan", num(tot.over, 1), True)}</div></div>'
        '<div class="panel"><h2>Expected idle slots</h2><p class="note">Top bar: as booked. '
        "Bottom bar: with the recommended extra bookings.</p>"
        + hbars(idle, "Expected idle slots by clinic, now and with the plan",
                lambda v: f"{v:,.0f}", ("now", "plan"), " to ")
        + '</div><div class="panel"><h2>Expected overflow patients</h2>'
        + hbars(over, "Expected overflow patients by clinic, now and with the plan",
                lambda v: f"{v:,.1f}", ("now", "plan"), " to ")
        + '</div><div class="panel"><h2>By clinic</h2>'
        + _table(["Clinic", *CLINIC_HEADERS],
                 [clinic_plan_line(c) for c in [*cp, tot]]) + "</div>")


def _fairness_tab(an: Analysis) -> str:
    if not an.groups:
        return ('<div class="panel"><h2>Fairness</h2><p class="note">Not available: no model '
                "was fit.</p></div>")
    out = [f'<div class="panel"><h2>How to use this</h2><p class="note">{_e(fr.NOTE)} Outreach '
           f"threshold: a predicted risk of {pct(an.policy.outreach_threshold, 0)} or more. "
           "False positive rate: flagged among patients who came. False negative rate: not "
           "flagged among patients who no-showed. Groups under "
           f"{an.policy.min_group} appointments are shown but not judged.</p></div>"]
    for dim, (label, _, _) in fr.GROUPS.items():
        gs = [g for g in an.groups if g.dim == dim]
        cal = [(g.key, g.observed or 0.0, g.mean_pred or 0.0) for g in gs if not g.small]
        err = [(g.key, g.fpr or 0.0, g.fnr or 0.0) for g in gs if not g.small]
        out.append(
            f'<div class="panel"><h2>{_e(label)}</h2><p class="note">Observed against '
            "predicted no-show rate (top and bottom bar), then false positive and false "
            "negative rate.</p>"
            + hbars(cal, f"Observed and predicted no-show rate by {label.lower()}",
                    names=("observed", "predicted"))
            + hbars(err, f"False positive and false negative rate by {label.lower()}",
                    names=("false positive", "false negative"))
            + _table([label, *GROUP_HEADERS], [group_line(g) for g in gs]) + "</div>")
    out.append('<div class="panel"><h2>Who sits in overbooked sessions</h2><p class="note">Share '
               "of each group's test appointments that fall in a session the plan books past "
               "its slot capacity, where an overflow patient is possible. A ratio far from 1.00 "
               "means one group carries the crowding.</p>")
    for dim, (label, _, _) in fr.GROUPS.items():
        out.append(_table([label, *EXPOSURE_HEADERS],
                          [exposure_line(e) for e in an.exposure if e.dim == dim]))
    out.append("</div>")
    return "".join(out)


def _rule_table(an: Analysis) -> str:
    rows = []
    for rule, (title, sev) in RULES.items():
        n = sum(1 for f in an.flags if f.rule == rule)
        rows.append(f'<tr><td class="mono">{rule}</td><td>{_e(title)}</td>'
                    f'<td><span class="sev {sev}">{sev}</span></td>'
                    f'<td class="n">{n}</td></tr>')
    return ('<div class="scroll"><table><thead><tr><th scope="col">Rule</th>'
            '<th scope="col">What</th><th scope="col">Severity</th>'
            f'<th scope="col" class="n">Flags</th></tr></thead><tbody>{"".join(rows)}'
            '</tbody></table></div>')


def _flag_table(an: Analysis) -> str:
    rules = sorted({f.rule for f in an.flags})
    buttons = '<button class="on" data-k="all">All</button>' + "".join(
        f'<button data-k="{r}">{r}</button>' for r in rules)
    rows = "".join(
        f'<tr data-rule="{f.rule}"><td class="mono id">{_e(f.id)}</td>'
        f'<td><span class="sev {f.severity}">{f.severity}</span></td>'
        f'<td>{_e(RULES[f.rule][0])}</td><td class="mono">{_e(f.source)}:{f.row}</td>'
        f'<td class="mono">{_e(f.subject)}</td><td class="detail">{_e(f.message)}</td></tr>'
        for f in an.flags)
    return (f'<div class="filters" id="rfilter">{buttons}</div><div class="scroll">'
            '<table id="flagtable"><thead><tr><th scope="col">ID</th><th scope="col">Severity</th>'
            '<th scope="col">Flag</th><th scope="col">Where</th><th scope="col">Subject</th>'
            '<th scope="col">Detail</th></tr>'
            f'</thead><tbody>{rows}</tbody></table></div>')


def to_html(an: Analysis) -> str:
    t = an.totals
    span = f"{an.first:%Y-%m} to {an.last:%Y-%m}" if an.first and an.last else "no usable months"
    sub = (f"As of {an.as_of} &middot; {span} &middot; {t['clinics']} clinics "
           f"&middot; {t['appointments_read']:,} appointments read")
    title = f"No-show: {an.org}"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_e(title)}</title>
<style>{CSS}</style>
</head>
<body>
<div class="wrap">
<header>
<div><h1>{_e(title)}</h1><div class="sub">{sub}</div></div>
<nav aria-label="Sections"><a href="#overview" class="on">Overview</a>
<a href="#rates">Rates</a><a href="#model">Model</a><a href="#overbooking">Overbooking</a>
<a href="#fairness">Fairness</a><a href="#flags">Flags</a>
<button id="theme" type="button" aria-label="Toggle theme">Theme</button></nav>
</header>
<main>
<section id="overview">
<div class="panel"><p class="note">{_e(NOTE)}</p><div class="tiles">{_tiles(an)}</div></div>
<div class="panel"><h2>No-show rate by month</h2>{_monthly(an)}</div>
<div class="panel"><h2>By clinic</h2>{_rate_chart(an.rates["clinic"], "No-show rate by clinic")}
{_rate_table(an.rates["clinic"], "Clinic")}</div>
</section>
<section id="rates">{_rates_tab(an)}</section>
<section id="model">{_model_tab(an)}</section>
<section id="overbooking">{_overbook_tab(an)}</section>
<section id="fairness">{_fairness_tab(an)}</section>
<section id="flags"><div class="panel"><h2>Data-quality flags ({len(an.flags)})</h2>
{_rule_table(an)}</div><div class="panel"><h2>Flagged rows</h2>{_flag_table(an)}</div>
</section>
</main>
<footer>no-show {__version__}. Synthetic data only. For outreach, never for denying care;
overbooking by group is an equity risk; flags are for review.</footer>
</div>
<script>{JS}</script>
</body>
</html>
"""
