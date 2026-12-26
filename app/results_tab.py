"""Tab 4: what was measured, on Banking77's held-out test set."""
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QHBoxLayout, QHeaderView, QScrollArea, QTableWidget,
                             QTableWidgetItem, QVBoxLayout, QWidget)

from triage.queues import QUEUES, pretty

from . import theme
from .widgets import card, label, section

# Identity of each engine in every chart: colour + marker + line style + direct label.
# Green and red sit at the colour-blindness floor, so markers and labels always go with
# them; the two neutrals are told apart by line style.
STYLE = {
    "ensemble": dict(color=theme.GREEN, marker="o", ls="-", lw=2.4, zorder=4),
    "v2": dict(color=theme.RED, marker="s", ls="-", lw=2.0, zorder=3),
    "v1": dict(color=theme.TEXT, marker="v", ls=":", lw=2.0, zorder=2),
    "tfidf": dict(color=theme.MUTED, marker="^", ls="--", lw=1.6, zorder=1),  # reference line
}
SHORT = {"ensemble": "Combined", "v2": "LSTM", "v1": "Word average", "tfidf": "TF-IDF baseline"}
ORDER = ["ensemble", "v2", "v1", "tfidf"]



def notes_html(R):
    """Plain-language findings, written from the measured numbers."""
    M = R["models"]
    t = lambda k: M[k]["test"]  # noqa: E731
    lc = R.get("learning_curve")
    items = [
        f"<b>The keyword baseline is hard to beat.</b> Banking77's intents are separated by specific words "
        f"(“pending” vs “failed”, “top up” vs “transfer”), and TF-IDF matches them exactly: "
        f"{t('tfidf')['intent_accuracy']:.1%} of intents, {t('tfidf')['queue_accuracy']:.1%} right team.",
        f"<b>Averaging word vectors blurs those words.</b> The word-average model "
        f"({t('v1')['intent_accuracy']:.1%}) is weaker than TF-IDF at every training size",
    ]
    if lc:
        items[-1] += (f", even with only {lc['per_class'][0]} examples per intent "
                      f"({lc['v1'][0]:.0%} vs {lc['tfidf'][0]:.0%}). The course lesson that embeddings win "
                      "with little data did not hold against a tuned keyword model here.")
    else:
        items[-1] += "."
    items.append(
        f"<b>The LSTM reads every word in order</b> and needs more data, but with all of it reaches "
        f"{t('v2')['intent_accuracy']:.1%}: far better than the word average, still below TF-IDF on its own.")
    if "ensemble" in M:
        e, mc = M["ensemble"], R.get("ensemble_vs_baseline", {})
        at = e["test_at_threshold"]
        line = (f"<b>They make different mistakes, so the best router uses both.</b> Averaging their "
                f"probabilities ({e['lstm_weight']:.0%} LSTM, chosen on validation) gives "
                f"{e['test']['intent_accuracy']:.1%} intent and {e['test']['queue_accuracy']:.1%} team accuracy")
        if mc:
            line += (f"; it fixes {mc['only_first_right']} messages TF-IDF gets wrong and breaks "
                     f"{mc['only_second_right']} (McNemar p = {mc['p_value']:.3f})")
        line += (f". At its threshold it auto-routes {at['coverage']:.1%} of messages, "
                 f"{at['auto_accuracy']:.1%} of them to the right team.")
        items.append(line)
    items.append("Each model was trained once; differences under about a point between single runs "
                 "should not be read as meaningful.")
    return "<br><br>".join(items)


def end_labels(ax, ends, dx, min_gap):
    """Direct labels just right of each line's last point, spread apart vertically
    (at least ``min_gap`` data units) so they never overlap. ``ends``: [(text, x, y)]."""
    ends = sorted(ends, key=lambda e: e[2])
    ys = [e[2] for e in ends]
    for i in range(1, len(ys)):  # push up
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    top = ax.get_ylim()[1]
    if ys and ys[-1] > top:  # shift back down if the stack ran off the top
        ys = [y - (ys[-1] - top) for y in ys]
        for i in range(len(ys) - 2, -1, -1):
            ys[i] = min(ys[i], ys[i + 1] - min_gap)
    for (text, x, _), y in zip(ends, ys):
        ax.text(x + dx, y, text, va="center", fontsize=9, color=theme.TEXT, clip_on=False)


class Chart(FigureCanvasQTAgg):
    """A matplotlib canvas with a hover tooltip on the nearest data point."""

    def __init__(self, height=3.4):
        self.fig = Figure(figsize=(6, height), dpi=100, facecolor=theme.SURFACE)
        super().__init__(self.fig)
        self.ax = self.fig.add_subplot(111)
        self.points = []  # (x, y, text)
        self.tip = None
        self.setMinimumHeight(int(height * 90))
        self.mpl_connect("motion_notify_event", self._hover)

    def style_axes(self, xlabel, ylabel):
        ax = self.ax
        ax.set_facecolor(theme.SURFACE)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(theme.BORDER)
        ax.tick_params(colors=theme.MUTED, labelsize=9, length=0)
        ax.grid(True, color=theme.TRACK, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel(xlabel, color=theme.MUTED, fontsize=9)
        ax.set_ylabel(ylabel, color=theme.MUTED, fontsize=9)
        self.tip = ax.annotate("", (0, 0), xytext=(10, 10), textcoords="offset points",
                               fontsize=9, color="white", zorder=10,
                               bbox=dict(boxstyle="round,pad=0.4", fc=theme.TEXT, ec="none"))
        self.tip.set_visible(False)

    def _hover(self, event):
        if self.tip is None:
            return
        if event.inaxes is not self.ax or not self.points:
            if self.tip.get_visible():
                self.tip.set_visible(False)
                self.draw_idle()
            return
        to_px = self.ax.transData.transform
        best, dist = None, 1e9
        for x, y, text in self.points:
            px, py = to_px((x, y))
            d = (px - event.x) ** 2 + (py - event.y) ** 2
            if d < dist:
                best, dist = (x, y, text), d
        if best and dist < 18 ** 2:
            self.tip.xy = best[:2]
            self.tip.set_text(best[2])
            self.tip.set_visible(True)
        else:
            self.tip.set_visible(False)
        self.draw_idle()


class ResultsTab(QWidget):
    def __init__(self, engines):
        super().__init__()
        self.setObjectName("Page")
        self.engines = engines
        R = engines.results
        M = R["models"]

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        page = QWidget()
        page.setObjectName("Page")
        scroll.setWidget(page)
        wrap = QVBoxLayout(self)
        wrap.setContentsMargins(0, 0, 0, 0)
        wrap.addWidget(scroll)
        outer = QVBoxLayout(page)
        outer.setContentsMargins(24, 20, 24, 24)
        outer.setSpacing(16)

        n_test = R["sizes"]["test"]
        outer.addWidget(label(
            f"All numbers are on Banking77's official test set ({n_test:,} real customer messages the "
            "models never saw). Settings were chosen on a separate validation split.", "Muted", wrap=True))

        # ---- headline tiles ------------------------------------------------
        tiles = QHBoxLayout()
        tiles.setSpacing(16)
        for key in [k for k in ORDER if k in M]:
            m = M[key]
            c, lay = card("ResultCard" if key == engines.default_key() else "Card")
            lay.addWidget(section(SHORT[key]))
            lay.addWidget(label(f"{m['test']['queue_accuracy']:.1%}", "BigNumber"))
            lay.addWidget(label("right team", "Small"))
            at = m["test_at_threshold"]
            lay.addWidget(label(
                f"Intent: {m['test']['intent_accuracy']:.1%} of 77.\nAt its threshold ({at['threshold']:.0%}) "
                f"it auto-routes {at['coverage']:.0%} of messages, {at['auto_accuracy']:.1%} to the right team.",
                "Small", wrap=True))
            if key == engines.default_key():
                lay.addWidget(label("Default engine (best on validation)", "Small"))
            tiles.addWidget(c)
        outer.addLayout(tiles)

        # ---- charts ----------------------------------------------------------
        charts = QHBoxLayout()
        charts.setSpacing(16)
        if "learning_curve" in R:
            c, lay = card()
            lay.addWidget(label("How many labelled examples does each model need?", "StepTitle"))
            lay.addWidget(label("Intent accuracy when trained on k examples of every intent.",
                                "Small", wrap=True))
            lay.addWidget(self._learning_chart(R["learning_curve"]))
            charts.addWidget(c)
        c, lay = card()
        lay.addWidget(label("How much can be automated safely?", "StepTitle"))
        lay.addWidget(label("Raising the threshold sends more messages to a person (left) and makes "
                            "the auto-routed ones more accurate (up). Dots: each engine's threshold.",
                            "Small", wrap=True))
        lay.addWidget(self._tradeoff_chart(M))
        charts.addWidget(c)
        outer.addLayout(charts)

        # ---- per-team table --------------------------------------------------
        c, lay = card()
        lay.addWidget(label("Right team, by team", "StepTitle"))
        queues = list(QUEUES)[:8]
        keys = [k for k in ORDER if k in M]
        t = QTableWidget(len(queues), len(keys) + 1)
        t.setHorizontalHeaderLabels(["Team"] + [SHORT[k] for k in keys])
        for r, q in enumerate(queues):
            t.setItem(r, 0, QTableWidgetItem(q))
            vals = [M[k]["test"]["per_queue_accuracy"][q] for k in keys]
            for col, v in enumerate(vals, start=1):
                item = QTableWidgetItem(f"{v:.1%}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if v == max(vals):
                    f = item.font()
                    f.setBold(True)
                    item.setFont(f)
                t.setItem(r, col, item)
        h, v = t.horizontalHeader(), t.verticalHeader()
        assert h is not None and v is not None
        h.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        v.setVisible(False)
        t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        t.setFixedHeight(40 + 31 * len(queues))
        t.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        lay.addWidget(t)
        outer.addWidget(c)

        # ---- where word order mattered ----------------------------------------
        ex = R.get("examples")
        if ex:
            c, lay = card()
            lay.addWidget(label("Where the LSTM beat the word average", "StepTitle"))
            cnt = ex["counts"]
            lay.addWidget(label(
                f"On the test set the LSTM fixed {cnt['v1_wrong_v2_right']} messages the word average got "
                f"wrong, and broke {cnt['v1_right_v2_wrong']}. Some of the fixes:", "Small", wrap=True))
            rows = []
            for e in ex["order_helps"][:6]:
                rows.append(f"“{e['text']}”<br>&nbsp;&nbsp;<span style='color:{theme.GREEN}'>LSTM: "
                            f"{pretty(e['v2'])}</span> &nbsp;·&nbsp; <span style='color:{theme.MUTED}'>"
                            f"word average: {pretty(e['v1'])}</span>")
            body = label("<br><br>".join(rows), wrap=True)
            body.setTextFormat(Qt.TextFormat.RichText)
            lay.addWidget(body)
            outer.addWidget(c)

        notes, lay = card()
        lay.addWidget(label("Reading these results", "StepTitle"))
        body = label(notes_html(R), wrap=True)
        body.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(body)
        outer.addWidget(notes)
        outer.addStretch()

    def _learning_chart(self, curve):
        ch = Chart()
        ax = ch.ax
        ks = curve["per_class"]
        xs = list(range(len(ks)))  # evenly spaced; the last point is "all" (~117 per intent)
        ends = []
        for key in ("tfidf", "v1", "v2"):
            st = dict(STYLE[key])
            ys = [v * 100 for v in curve[key]]
            ax.plot(xs, ys, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["zorder"],
                    marker=st["marker"], ms=7, mec=theme.SURFACE, mew=1.5)
            ends.append((SHORT[key], xs[-1], ys[-1]))
            ch.points += [(x, y, f"{SHORT[key]}\n{k} per intent: {y:.1f}%") for x, y, k in zip(xs, ys, ks)]
        ax.set_xticks(xs, [str(k) for k in ks[:-1]] + [f"all ({ks[-1]})"])
        ax.set_ylim(0, 100)
        ax.set_xlim(-0.2, len(xs) - 1 + 1.3)
        end_labels(ax, ends, dx=0.12, min_gap=6)
        ch.style_axes("labelled examples per intent", "intent accuracy (%)")
        ch.fig.tight_layout()
        return ch

    def _tradeoff_chart(self, M):
        ch = Chart()
        ax = ch.ax
        ends = []
        for key in [k for k in reversed(ORDER) if k in M]:
            st = STYLE[key]
            rows = M[key]["threshold_curve_test"]
            xs = [r["coverage"] * 100 for r in rows]
            ys = [r["accuracy"] * 100 for r in rows]
            ax.plot(xs, ys, color=st["color"], ls=st["ls"], lw=st["lw"], zorder=st["zorder"])
            at = M[key]["test_at_threshold"]
            px, py = at["coverage"] * 100, at["auto_accuracy"] * 100
            ax.plot([px], [py], marker=st["marker"], ms=9, color=st["color"], mec=theme.SURFACE,
                    mew=1.5, zorder=5)
            ends.append((SHORT[key], xs[0], ys[0]))  # threshold 0 = everything auto-routed
            ch.points += [(x, y, f"{SHORT[key]} · threshold {r['threshold']:.0%}\n"
                                 f"auto-routes {x:.0f}%, {y:.1f}% right")
                          for x, y, r in zip(xs, ys, rows)]
        lo = min(r["accuracy"] for k in M for r in M[k]["threshold_curve_test"]) * 100
        ax.set_ylim(max(50, lo - 2), 100.5)
        ax.set_xlim(0, 100)
        end_labels(ax, ends, dx=1.5, min_gap=(100.5 - max(50, lo - 2)) * 0.07)
        ch.style_axes("messages auto-routed (%)", "right team among auto-routed (%)")
        ch.fig.tight_layout()
        return ch
