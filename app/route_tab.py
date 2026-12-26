"""Tab 1: route one message and explain the decision."""
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (QHBoxLayout, QPlainTextEdit, QPushButton, QSlider, QVBoxLayout,
                             QWidget)

from triage.queues import pretty
from triage.router import route

from . import theme
from .widgets import (LEGEND, ConfidenceBar, FlowLayout, ScoreRows, card, highlight_html, label,
                      section, step_title)

EXAMPLES = [
    "I ordered my card two weeks ago and it still hasn't arrived",
    "There's a payment on my statement I never made",
    "Why was I charged a fee for taking cash out at the ATM?",
    "The money I sent to my landlord yesterday hasn't reached him",
    "My top-up was reverted, where did the money go?",
    "The cash machine swallowed my card",
    "What rate do you use to convert pounds to euros?",
    "I moved house and need to change my address",
    "Can I get a virtual card for online shopping?",
    "My phone was stolen and the app is logged in",
]


class RouteTab(QWidget):
    threshold_changed = pyqtSignal(float)

    def __init__(self, engines, engine_key_fn):
        super().__init__()
        self.setObjectName("Page")
        self.engines = engines
        self.engine_key = engine_key_fn
        self.threshold = 0.5

        outer = QHBoxLayout(self)
        outer.setContentsMargins(24, 20, 24, 20)
        outer.setSpacing(20)

        # ---- left: input + explanation --------------------------------
        left = QVBoxLayout()
        left.setSpacing(16)
        in_card, lay = card()
        lay.addLayout(step_title(1, "Paste or type a customer message"))
        self.box = QPlainTextEdit()
        self.box.setObjectName("MessageBox")
        self.box.setPlaceholderText("e.g. “I topped up with my card but the balance hasn’t changed”")
        self.box.setFixedHeight(96)
        lay.addWidget(self.box)
        lay.addWidget(label("Or try one of these:", "Small"))
        chips = QWidget()
        flow = FlowLayout(chips)
        for text in EXAMPLES:
            b = QPushButton(text)
            b.setObjectName("Chip")
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, t=text: self.set_message(t))
            flow.addWidget(b)
        lay.addWidget(chips)
        row = QHBoxLayout()
        self.go = QPushButton("Route message")
        self.go.setObjectName("Primary")
        self.go.setCursor(Qt.CursorShape.PointingHandCursor)
        self.go.clicked.connect(self.run)
        row.addWidget(self.go)
        row.addWidget(label("Routes as you type · Ctrl/⌘ + Enter", "Small"))
        row.addStretch()
        lay.addLayout(row)
        left.addWidget(in_card)

        why_card, lay = card()
        lay.addLayout(step_title(3, "Why it went there"))
        self.why = label("", wrap=True)
        self.why.setTextFormat(Qt.TextFormat.RichText)
        self.why.setMinimumHeight(60)
        lay.addWidget(self.why)
        legend = label(LEGEND, "Small", wrap=True)
        legend.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(legend)
        lay.addWidget(label("Each word is removed in turn; the shading shows how much the chosen "
                            "intent's probability drops without it.", "Small", wrap=True))
        left.addWidget(why_card)
        left.addStretch()
        outer.addLayout(left, 11)

        # ---- right: the decision ---------------------------------------
        res_card, lay = card("ResultCard")
        lay.addLayout(step_title(2, "Where it goes"))
        self.placeholder = label("Type or pick a message to see which team should handle it.",
                                 "Placeholder", wrap=True)
        lay.addWidget(self.placeholder)

        self.result = QWidget()
        r = QVBoxLayout(self.result)
        r.setContentsMargins(0, 0, 0, 0)
        r.setSpacing(8)
        pill_row = QHBoxLayout()
        self.pill = label("")
        self.urgent = label("URGENT")
        self.urgent.setStyleSheet(theme.PILL["urgent"])
        pill_row.addWidget(self.pill)
        pill_row.addWidget(self.urgent)
        pill_row.addStretch()
        r.addLayout(pill_row)
        r.addWidget(section("Team"))
        self.queue = label("", "QueueName")
        r.addWidget(self.queue)
        r.addWidget(section("Intent"))
        self.intent = label("", "IntentName", wrap=True)
        r.addWidget(self.intent)
        r.addSpacing(6)
        self.conf_text = label("", "Small")
        r.addWidget(self.conf_text)
        self.conf = ConfidenceBar()
        r.addWidget(self.conf)

        th_row = QHBoxLayout()
        th_row.addWidget(label("Send to a person below", "Small"))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 99)
        self.slider.valueChanged.connect(self._slider_moved)
        th_row.addWidget(self.slider, 1)
        self.th_value = label("", "Small")
        self.th_value.setFixedWidth(36)
        th_row.addWidget(self.th_value)
        r.addLayout(th_row)
        self.th_note = label("", "Small", wrap=True)
        r.addWidget(self.th_note)

        r.addSpacing(8)
        r.addWidget(section("Most likely intents"))
        self.alts = ScoreRows(3, name_width=230)
        r.addWidget(self.alts)
        r.addSpacing(4)
        r.addWidget(section("All teams"))
        self.teams = ScoreRows(9, name_width=170)
        r.addWidget(self.teams)
        r.addSpacing(4)
        r.addWidget(section("Second opinion"))
        self.second = label("", "Small", wrap=True)
        self.second.setTextFormat(Qt.TextFormat.RichText)
        r.addWidget(self.second)
        lay.addWidget(self.result)
        lay.addStretch()
        self.result.hide()
        outer.addWidget(res_card, 9)

        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(350)
        self.timer.timeout.connect(self.run)
        self.box.textChanged.connect(self.timer.start)
        for keys in ("Ctrl+Return", "Meta+Return"):
            QShortcut(QKeySequence(keys), self.box).activated.connect(self.run)
        self.why.setText(highlight_html([]))

    # ---- behaviour --------------------------------------------------------
    def set_message(self, text):
        self.box.setPlainText(text)
        self.run()

    def engine_changed(self):
        self.set_threshold(self.engines.threshold(self.engine_key()), calibrated=True)
        self.run()

    def set_threshold(self, value, calibrated=False):
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(value * 100)))
        self.slider.blockSignals(False)
        self.threshold = value
        self.th_value.setText(f"{value:.0%}")
        self._update_th_note(calibrated)

    def _update_th_note(self, calibrated):
        target = self.engines.results["target_accuracy"]
        if calibrated:
            self.th_note.setText(f"Calibrated so that auto-routed messages reach {target:.0%} team "
                                 "accuracy on held-out data. Drag to trade automation for safety.")
        else:
            self.th_note.setText("Custom threshold. Higher sends more messages to a person; "
                                 "see “How well it works” for the trade-off.")

    def _slider_moved(self, v):
        self.threshold = v / 100
        self.th_value.setText(f"{self.threshold:.0%}")
        self._update_th_note(False)
        self.threshold_changed.emit(self.threshold)
        self.run()

    def run(self):
        text = self.box.toPlainText().strip()
        if not text:
            self.result.hide()
            self.placeholder.show()
            self.why.setText(highlight_html([]))
            return
        key = self.engine_key()
        d = route(self.engines.models[key], text, threshold=self.threshold)
        self.placeholder.hide()
        self.result.show()

        if d.needs_human:
            self.pill.setStyleSheet(theme.PILL["human"])
            self.pill.setText("Send to a person" if any(t.known for t in d.tokens)
                              else "No words recognised · send to a person")
        else:
            self.pill.setStyleSheet(theme.PILL["go"])
            self.pill.setText("Auto-route")
        self.urgent.setVisible(d.urgent)
        self.queue.setText(d.queue)
        self.intent.setText(d.intent_label)
        self.conf_text.setText(f"Team confidence {d.confidence:.0%}  ·  intent {d.intent_confidence:.0%}")
        self.conf.set(d.confidence, self.threshold)
        self.alts.set([(pretty(i), p) for i, _, p in d.alternatives], highlight=d.intent_label)
        teams = sorted(d.queue_scores.items(), key=lambda kv: -kv[1])
        self.teams.set(teams, highlight=d.queue)
        self.why.setText(highlight_html(d.tokens))

        others = []
        for k in self.engines.keys():
            if k == key:
                continue
            o = route(self.engines.models[k], text, threshold=self.threshold, explain=False)
            agree = "agrees" if o.queue == d.queue else "<b>disagrees</b>"
            others.append(f"<b>{self.engines.labels[k]}</b> {agree}: {o.queue} › "
                          f"{o.intent_label} ({o.confidence:.0%})")
        self.second.setText("<br>".join(others))
