"""Manim scenes of the presentation (random walk, Dickey-Fuller, Monte Carlo).

Text and formulas are set with Typst, so no LaTeX is needed:
    pip install "manim[typst]"
    manim -r 1920,1080 --fps 30 scenes.py RandomWalk DickeyFuller MonteCarlo

Every number comes from the project code (dataset.py, models.py, strategy.py) one folder up.
Fonts (IBM Plex Sans, Fira Math) are in fonts/, under the SIL Open Font License.
"""
import os
import sys
import warnings

import numpy as np
from manim import *
from scipy import stats

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, PROJECT)

from dataset import load                       # noqa: E402
from models import ARMA                        # noqa: E402
import strategy as st                          # noqa: E402

# ---------------------------------------------------------------- look
BG = "#1C2230"
INK = "#E6EDF3"
MUTED = "#8B96A8"
FAINT = "#3A4458"
BLUE_ = "#338CED"     # model / H0
ORANGE_ = "#E76624"   # observed IEF
AQUA_ = "#00A888"     # alternative world
FONTS = [os.path.join(HERE, "fonts")]
PRE = ('#set text(font: "IBM Plex Sans", fill: rgb("#E6EDF3"))\n'
       '#show math.equation: set text(font: "Fira Math")')
config.background_color = BG


def tx(s, size=30, color=INK):
    return Typst(s, typst_preamble=PRE, font_paths=FONTS, font_size=size).set_color(color)


def mx(s, size=34, color=INK):
    return MathTypst(s, typst_preamble=PRE, font_paths=FONTS, font_size=size).set_color(color)


def polyline(axes, x, y, color, width=3, opacity=1.0):
    pts = [axes.c2p(a, b) for a, b in zip(x, y)]
    return VMobject().set_points_as_corners(pts).set_stroke(color, width, opacity)


def axis_style():
    return {"color": FAINT, "stroke_width": 2, "include_ticks": False}


# ---------------------------------------------------------------- data
df = load()
P = df["adj_close"].values
p = 100 * np.log(P)
r = np.diff(p)
years = df.index.year + (df.index.month - 1) / 12


# ======================================================================
class RandomWalk(Scene):
    """Observed log-price against random walks simulated from the estimated model."""

    def construct(self):
        rw = ARMA.random_walk(drift=True)
        rw.train(p)
        mu, sigma = rw.c, np.sqrt(rw.sigma2)
        rel = p - p[0]
        sims = [rw.simulate(len(p), seed=s, y0=p[0]) - p[0] for s in range(40)]
        t = np.arange(len(p))

        axes = Axes(x_range=[2002.5, 2027, 4], y_range=[-40, 180, 40], x_length=10.4, y_length=4.5,
                    axis_config=axis_style(), tips=False).to_edge(DOWN, buff=0.75).to_edge(LEFT, buff=1.2)
        grid = VGroup(*[DashedLine(axes.c2p(2002.5, v), axes.c2p(2027, v), dash_length=0.06,
                                   stroke_width=1, stroke_color=FAINT) for v in (0, 40, 80, 120, 160)])
        ylabels = VGroup(*[tx(f"{v}", 20, MUTED).next_to(axes.c2p(2002.5, v), LEFT, buff=0.15)
                           for v in (0, 40, 80, 120, 160)])
        xlabels = VGroup(*[tx(f"{y}", 20, MUTED).next_to(axes.c2p(y, -40), DOWN, buff=0.18)
                           for y in (2006, 2010, 2014, 2018, 2022, 2026)])
        ytitle = tx("log-price, change since Aug 2002 (%)", 20, MUTED).next_to(axes, UP, buff=0.12).align_to(ylabels, LEFT)

        eq = mx("p_t = p_(t-1) + mu + epsilon_t", 44).to_corner(UL, buff=0.55)
        eq_sub = tx("random walk with drift, fitted on IEF", 26, MUTED).next_to(eq, DOWN, buff=0.12).align_to(eq, LEFT)

        self.play(FadeIn(grid), Create(axes), FadeIn(ylabels), FadeIn(xlabels), FadeIn(ytitle), run_time=1.0)
        self.play(Write(eq), FadeIn(eq_sub, shift=UP * 0.1), run_time=1.2)
        self.wait(0.4)

        obs = polyline(axes, years, rel, ORANGE_, 4)
        obs_lab = tx("IEF, observed", 24, ORANGE_).next_to(axes.c2p(years[-1], rel[-1]), RIGHT, buff=0.15)
        self.play(Create(obs), run_time=3.0, rate_func=linear)
        self.play(FadeIn(obs_lab), run_time=0.4)
        self.wait(0.6)

        paths = VGroup(*[polyline(axes, years, s, BLUE_, 2, 0.32) for s in sims])
        sim_lab = tx("40 random walks simulated from the fitted model", 24, BLUE_).to_corner(UR, buff=0.6)
        self.play(LaggedStart(*[Create(m, rate_func=linear) for m in paths], lag_ratio=0.02, run_time=3.2),
                  FadeIn(sim_lab))
        self.bring_to_front(obs)
        self.wait(0.5)

        drift = DashedLine(axes.c2p(years[0], 0), axes.c2p(years[-1], mu * t[-1]), dash_length=0.12,
                           stroke_width=3, stroke_color=INK)
        up = polyline(axes, years, mu * t + 1.96 * sigma * np.sqrt(t), INK, 2.5, 0.9)
        lo = polyline(axes, years, mu * t - 1.96 * sigma * np.sqrt(t), INK, 2.5, 0.9)
        band_lab = VGroup(tx("95% cone", 24, INK), mx("mu t plus.minus 1.96 sigma sqrt(t)", 30, INK)).arrange(RIGHT, buff=0.25)
        band_lab.next_to(sim_lab, DOWN, buff=0.25).align_to(sim_lab, RIGHT)
        self.play(Create(drift), Create(up), Create(lo), run_time=1.6)
        self.play(FadeIn(band_lab, shift=UP * 0.1), run_time=0.6)
        self.wait(0.6)

        var = mx("op(\"Var\")(p_t - p_0) = t sigma^2", 32, INK).next_to(band_lab, DOWN, buff=0.22).align_to(sim_lab, RIGHT)
        self.play(Write(var), run_time=1.0)
        self.play(obs.animate.set_stroke(width=8), rate_func=there_and_back, run_time=1.2)
        self.wait(2.0)


# ======================================================================
class DickeyFuller(Scene):
    """Why the unit-root test needs its own critical values."""

    def construct(self):
        # Dickey-Fuller distribution of tau (regression with a constant, T = 291) by simulation
        rng = np.random.default_rng(7)
        N, T = 40_000, len(p) - 1
        e = rng.normal(size=(N, T + 1))
        y = np.cumsum(e, axis=1)
        dy, ylag = np.diff(y, axis=1), y[:, :-1]
        xm = ylag - ylag.mean(axis=1, keepdims=True)
        ym = dy - dy.mean(axis=1, keepdims=True)
        delta = (xm * ym).sum(axis=1) / (xm**2).sum(axis=1)
        resid = ym - delta[:, None] * xm
        s2 = (resid**2).sum(axis=1) / (T - 2)
        tau = delta / np.sqrt(s2 / (xm**2).sum(axis=1))
        kde = stats.gaussian_kde(tau, bw_method=0.12)
        crit_df, crit_n, tau_obs = -2.8715, -1.645, -2.06

        axes = Axes(x_range=[-5, 3.2, 1], y_range=[0, 0.7, 0.2], x_length=11.8, y_length=4.9,
                    axis_config=axis_style(), tips=False).to_edge(DOWN, buff=0.95)
        xlabels = VGroup(*[tx(f"{v}".replace("-", "−"), 22, MUTED).next_to(axes.c2p(v, 0), DOWN, buff=0.18)
                           for v in range(-5, 4)])
        title = tx("The t-statistic of δ under H₀: unit root", 34).to_corner(UL, buff=0.55)
        reg = mx("Delta p_t = alpha + delta p_(t-1) + e_t, quad H_0: delta = 0", 30, MUTED).next_to(title, DOWN, buff=0.18).align_to(title, LEFT)
        self.play(Create(axes), FadeIn(xlabels), FadeIn(title), FadeIn(reg), run_time=1.2)

        normal = axes.plot(lambda x: stats.norm.pdf(x), x_range=[-5, 3.2], color=MUTED, stroke_width=3)
        n_lab = tx("N(0, 1)", 24, MUTED).next_to(axes.c2p(0.9, stats.norm.pdf(0.9)), UR, buff=0.1)
        self.play(Create(normal), FadeIn(n_lab), run_time=1.4)
        self.wait(0.3)

        df_curve = axes.plot(lambda x: float(kde(x)[0]), x_range=[-5, 3.2, 0.02], color=BLUE_, stroke_width=4)
        d_lab = tx("Dickey–Fuller (simulated)", 24, BLUE_).next_to(axes.c2p(-1.3, float(kde(-1.3)[0])), UR, buff=0.12)
        self.play(Create(df_curve), FadeIn(d_lab), run_time=1.8)
        self.wait(0.5)

        top = 0.64
        tail = axes.get_area(df_curve, x_range=[-5, crit_df], color=BLUE_, opacity=0.45)
        c_line = DashedLine(axes.c2p(crit_df, 0), axes.c2p(crit_df, top), dash_length=0.08, stroke_width=3, stroke_color=BLUE_)
        c_lab = tx("5% critical value −2.87", 22, BLUE_).next_to(axes.c2p(crit_df, top), LEFT, buff=0.12)
        n_line = DashedLine(axes.c2p(crit_n, 0), axes.c2p(crit_n, top), dash_length=0.08, stroke_width=3, stroke_color=MUTED)
        n_clab = tx("normal: −1.65", 22, MUTED).next_to(axes.c2p(crit_n, top), RIGHT, buff=0.12)
        self.play(FadeIn(tail), Create(c_line), FadeIn(c_lab), run_time=1.2)
        self.play(Create(n_line), FadeIn(n_clab), run_time=0.8)
        self.wait(0.6)

        y_obs = float(kde(tau_obs)[0])
        dot = Dot(axes.c2p(tau_obs, 0), radius=0.11, color=ORANGE_)
        stem = Line(axes.c2p(tau_obs, 0), axes.c2p(tau_obs, y_obs), stroke_width=5, color=ORANGE_)
        o_lab = VGroup(tx("IEF log-price", 24, ORANGE_), tx("τ = −2.06", 30, ORANGE_)).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        o_lab.move_to(axes.c2p(-4.15, 0.38))
        lead = Line(o_lab.get_right() + RIGHT * 0.1, axes.c2p(tau_obs, y_obs), stroke_width=2, color=ORANGE_)
        self.play(GrowFromPoint(stem, axes.c2p(tau_obs, 0)), FadeIn(dot, scale=0.5), run_time=0.8)
        self.play(Create(lead), FadeIn(o_lab, shift=RIGHT * 0.1), run_time=0.6)
        self.wait(0.8)

        verdict = VGroup(
            tx("−2.06 > −2.87: the unit root is not rejected", 28, INK),
            tx("with normal critical values it would be (wrongly) rejected", 22, MUTED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).to_corner(UR, buff=0.6)
        self.play(FadeIn(verdict, shift=LEFT * 0.2), run_time=0.8)
        self.wait(1.2)

        ret = tx("returns: τ = −16.8, far off the left edge → stationary", 22, AQUA_)
        ret.next_to(verdict, DOWN, buff=0.18).align_to(verdict, LEFT)
        self.play(FadeIn(ret, shift=LEFT * 0.2), run_time=0.7)
        self.wait(2.2)


# ======================================================================
class MonteCarlo(Scene):
    """Monte Carlo validation of the trend rule, then the power check."""

    def construct(self):
        best = ARMA(0, 0)
        best.train(r)
        n_eval = len(r) - 60
        R0 = st.simulate_model(best, 10_000, len(r), seed=1)
        mc = st.monte_carlo(R0, n_eval)
        d_sma = (mc["Trend SMA(12)"] - mc["Buy & hold"]).values
        d_ar0 = (mc["AR(1) timing"] - mc["Buy & hold"]).values
        mu, s = r.mean(), r.std(ddof=1)
        R1 = st.simulate_arma(mu * 0.7, [0.3], [], s * np.sqrt(1 - 0.09), 10_000, len(r), seed=3)
        mc1 = st.monte_carlo(R1, n_eval)
        d_ar1 = (mc1["AR(1) timing"] - mc1["Buy & hold"]).values
        obs_sma, p_sma = 0.0258, (1 + (d_sma >= 0.0258).sum()) / (len(d_sma) + 1)
        crit = np.quantile(d_ar0, 0.95)
        power = (d_ar1 > crit).mean()

        bins = np.linspace(-0.6, 0.6, 61)
        width = bins[1] - bins[0]
        axes = Axes(x_range=[-0.6, 0.6, 0.2], y_range=[0, 0.075, 0.025], x_length=11.6, y_length=4.4,
                    axis_config=axis_style(), tips=False).to_edge(DOWN, buff=1.0)
        xl = VGroup(*[tx(f"{v:+.1f}".replace("-", "−").replace("+0.0", "0"), 22, MUTED)
                      .next_to(axes.c2p(v, 0), DOWN, buff=0.18) for v in np.arange(-0.6, 0.61, 0.2)])
        xt = tx("Sharpe of the rule − Sharpe of buy & hold", 22, MUTED).next_to(xl, DOWN, buff=0.12)
        title = tx("10,000 histories of an efficient market", 34).to_corner(UL, buff=0.55)
        sub = tx("trend rule (in only when price > 12-month average) vs buy & hold, same 231 months", 24, MUTED).next_to(title, DOWN, buff=0.12).align_to(title, LEFT)
        self.play(Create(axes), FadeIn(xl), FadeIn(xt), FadeIn(title), FadeIn(sub), run_time=1.2)

        n = ValueTracker(1)

        def bars_for(data, count, color, opacity=0.85):
            top = np.histogram(data, bins=bins)[0].max()      # heights scaled to the final histogram
            h, _ = np.histogram(data[:count], bins=bins)
            g = VGroup()
            for k, hk in enumerate(h):
                if hk <= 0:
                    continue
                x0 = bins[k]
                rect = Rectangle(width=axes.x_length * width / 1.2 * 0.86, height=max(0.62 * axes.y_length * hk / top, 1e-3),
                                 stroke_width=0, fill_color=color, fill_opacity=opacity)
                rect.move_to(axes.c2p(x0 + width / 2, 0), aligned_edge=DOWN)
                g.add(rect)
            return g

        hist = always_redraw(lambda: bars_for(d_sma, int(n.get_value()), BLUE_))
        counter = always_redraw(lambda: tx(f"histories: {int(n.get_value()):,}", 26, BLUE_).to_corner(UR, buff=0.6))
        self.add(hist, counter)
        self.wait(0.3)
        self.play(n.animate.set_value(10_000), run_time=4.0, rate_func=rate_functions.ease_in_quad)
        hist.clear_updaters()
        counter.clear_updaters()
        self.wait(0.5)

        tail = VGroup(*[b for b in hist if axes.p2c(b.get_center())[0] >= obs_sma])
        line = Line(axes.c2p(obs_sma, 0), axes.c2p(obs_sma, 0.056), stroke_width=5, color=ORANGE_)
        lab = tx("IEF: +0.026", 26, ORANGE_).next_to(line, UP, buff=0.1)
        self.play(GrowFromPoint(line, axes.c2p(obs_sma, 0)), FadeIn(lab), run_time=0.8)
        self.play(tail.animate.set_fill(ORANGE_, opacity=0.55), run_time=0.8)
        pv = VGroup(tx(f"p = {p_sma:.2f}", 40, ORANGE_),
                    tx("luck does this in 1 history out of 7", 24, INK)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        pv.next_to(axes.c2p(0.2, 0.06), RIGHT, buff=0)
        self.play(FadeIn(pv, shift=LEFT * 0.2), run_time=0.7)
        self.wait(2.2)

        # ---- power check
        self.play(FadeOut(VGroup(hist, line, lab, pv, counter)), run_time=0.6)
        title2 = tx("Would the check notice real predictability?", 34).to_corner(UL, buff=0.55)
        sub2 = tx("AR(1) timing rule: efficient world vs a world with autocorrelation 0.3", 24, MUTED).next_to(title2, DOWN, buff=0.12).align_to(title2, LEFT)
        self.play(ReplacementTransform(title, title2), ReplacementTransform(sub, sub2), run_time=0.8)

        h0 = bars_for(d_ar0, len(d_ar0), BLUE_, 0.85)
        h1 = bars_for(d_ar1, len(d_ar1), AQUA_, 0.75)
        l0 = tx("efficient world, φ = 0", 24, BLUE_).move_to(axes.c2p(-0.6, 0.068), aligned_edge=LEFT)
        l1 = tx("predictable world, φ = 0.3", 24, AQUA_).next_to(l0, DOWN, buff=0.12).align_to(l0, LEFT)
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in h0], lag_ratio=0.01), FadeIn(l0), run_time=1.2)
        self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in h1], lag_ratio=0.01), FadeIn(l1), run_time=1.4)
        cl = DashedLine(axes.c2p(crit, 0), axes.c2p(crit, 0.052), dash_length=0.08, stroke_width=3, stroke_color=INK)
        cl_lab = tx("95th percentile under H₀", 22, INK).next_to(cl, UP, buff=0.1)
        self.play(Create(cl), FadeIn(cl_lab), run_time=0.8)
        pw = VGroup(tx(f"detected in {power:.0%} of histories", 30, AQUA_),
                    tx("estimated φ for IEF: 0.02", 24, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        pw.move_to(axes.c2p(0.6, 0.068), aligned_edge=RIGHT)
        self.play(FadeIn(pw, shift=LEFT * 0.2), run_time=0.7)
        self.wait(2.5)
