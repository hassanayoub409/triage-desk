"""Tab 3: teach the word-meaning model a new intent from a handful of examples."""
import html
import re

from PyQt6.QtCore import QObject, Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (QComboBox, QHBoxLayout, QLineEdit, QPlainTextEdit, QProgressBar,
                             QPushButton, QWidget)

from triage.queues import QUEUES, pretty
from triage.router import route, route_many
from triage.teach import Teacher

from . import theme
from .widgets import ConfidenceBar, card, label, section, step_title

DEFAULT_NAME = "Savings and interest"
DEFAULT_TEAM = "Savings (new team)"
DEFAULT_EXAMPLES = """What interest rate do you pay on savings?
Do I earn interest on my balance?
How much interest will my savings account earn?
Is there a savings account with interest?
Can I open a savings pot?
When is interest paid into my account?
What is the annual interest on deposits?
How do I start saving money with you?"""
TRY_TEXT = "Do you offer a high yield savings option?"
# Phrasings that share few words with the examples, plus two that belong elsewhere.
CHECK_TEXT = """Will my money grow if I leave it in the account?
What's the yearly rate on my deposit?
How much do I earn from interest each month?
Is it worth keeping my savings here?
What return do I get on my savings?
My card still hasn't arrived
I want to top up with Apple Pay"""


class _Worker(QObject):
    progress = pyqtSignal(int, int, str)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, teacher, spec):
        super().__init__()
        self.teacher, self.spec = teacher, spec

    def run(self):
        try:
            self.done.emit(self.teacher.teach(self.spec, progress=self.progress.emit))
        except Exception as e:  # shown to the user rather than crashing the app
            self.failed.emit(str(e))


class TeachTab(QWidget):
    taught = pyqtSignal(object)

    def __init__(self, engines):
        super().__init__()
        self.setObjectName("Page")
        self.engines = engines
        self.teacher = Teacher(engines.models["v2"])
        self.model = None
        self.spec = {}
        self._thread = None

        outer = QHBoxLayout(self)
        outer.setContentsMargins(24, 20, 24, 20)
        outer.setSpacing(20)

        c, lay = card()
        lay.addLayout(step_title(1, "Describe the new intent"))
        lay.addWidget(label("Support desks add new request types all the time. Give the new intent a "
                            "name, a team and a few example messages. The trained LSTM is kept frozen "
                            "and only its final layer is retrained (transfer learning), so it takes "
                            "seconds, not the half hour of a full training run.",
                            "Small", wrap=True))
        lay.addWidget(section("Intent name"))
        self.name = QLineEdit(DEFAULT_NAME)
        lay.addWidget(self.name)
        lay.addWidget(section("Team"))
        self.team = QComboBox()
        self.team.setEditable(True)
        self.team.addItems([DEFAULT_TEAM] + list(QUEUES))
        lay.addWidget(self.team)
        lay.addWidget(section("Example messages · one per line, 5–20 works well"))
        self.examples = QPlainTextEdit(DEFAULT_EXAMPLES)
        self.examples.setFixedHeight(190)
        lay.addWidget(self.examples)
        row = QHBoxLayout()
        self.train_btn = QPushButton("Teach the model")
        self.train_btn.setObjectName("Primary")
        self.train_btn.clicked.connect(self.start)
        row.addWidget(self.train_btn)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.hide()
        row.addWidget(self.bar, 1)
        lay.addLayout(row)
        self.status = label("", "Small", wrap=True)
        self.status.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.status)
        lay.addStretch()
        outer.addWidget(c, 1)

        c2, lay = card("ResultCard")
        lay.addLayout(step_title(2, "Try it on messages it hasn't seen"))
        self.try_box = QLineEdit(TRY_TEXT)
        self.try_box.setPlaceholderText("Type a message…")
        self.try_box.textChanged.connect(self._try)
        lay.addWidget(self.try_box)
        self.try_queue = label("Teach the model first.", "QueueName")
        self.try_intent = label("", "IntentName", wrap=True)
        self.try_conf = ConfidenceBar()
        self.try_note = label("", "Small", wrap=True)
        for w in (self.try_queue, self.try_intent, self.try_conf, self.try_note):
            lay.addWidget(w)
        lay.addSpacing(8)
        lay.addWidget(section("Check several at once · one per line"))
        self.check_box = QPlainTextEdit(CHECK_TEXT)
        self.check_box.setFixedHeight(130)
        self.check_box.textChanged.connect(self._check)
        lay.addWidget(self.check_box)
        self.check_out = label("", wrap=True)
        self.check_out.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.check_out)
        lay.addSpacing(8)
        lay.addWidget(section("What to expect"))
        lay.addWidget(label(
            "The LSTM reads messages through GloVe word vectors, so a new phrasing can be recognised "
            "when its words <i>mean</i> something close to your examples (“high yield” ≈ “interest”) "
            "even if they never appeared in them. It is not magic: phrasings far from every example "
            "still drift to an existing intent, and more, more varied examples help most. "
            "The taught model is added to the engine list at the top, so the other tabs can use it.",
            "Small", wrap=True))
        lay.addStretch()
        outer.addWidget(c2, 1)

    def start(self):
        name = re.sub(r"\s+", "_", self.name.text().strip().lower())
        team = self.team.currentText().replace("(new team)", "").strip() or "Custom"
        examples = [l.strip() for l in self.examples.toPlainText().splitlines() if l.strip()]
        if not name or len(examples) < 3:
            self.status.setText(f"<span style='color:{theme.RED}'>Give the intent a name and at "
                                "least 3 example messages.</span>")
            return
        self.spec[name] = (team, examples)
        self.train_btn.setEnabled(False)
        self.bar.setValue(0)
        self.bar.show()
        self.status.setText("Starting…")
        self._thread = QThread(self)
        self._worker = _Worker(self.teacher, dict(self.spec))
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._progress)
        self._worker.done.connect(self._finished)
        self._worker.failed.connect(self._failed)
        self._worker.done.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.start()

    def _progress(self, i, n, stage):
        self.bar.setValue(int(100 * i / n))
        self.status.setText(f"{stage}…")

    def _join_thread(self):
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait()
            self._thread = None

    def _finished(self, model):
        self._join_thread()
        self.model = model
        self.bar.hide()
        self.train_btn.setEnabled(True)
        names = ", ".join(f"<b>{pretty(n)}</b> → {t}" for n, (t, _) in self.spec.items())
        self.status.setText(f"<span style='color:{theme.GREEN}'>Learned {names}.</span> "
                            "Add another intent the same way, or try it on the right.")
        self.taught.emit(model)
        self._try()
        self._check()

    def _failed(self, message):
        self._join_thread()
        self.bar.hide()
        self.train_btn.setEnabled(True)
        self.status.setText(f"<span style='color:{theme.RED}'>Training failed: {message}</span>")

    def _try(self):
        text = self.try_box.text().strip()
        if self.model is None or not text:
            return
        d = route(self.model, text, threshold=self.engines.threshold("taught"), explain=False)
        self.try_queue.setText(d.queue)
        self.try_intent.setText(d.intent_label)
        self.try_conf.set(d.confidence)
        new = d.intent in self.spec
        colour = theme.GREEN if new else theme.MUTED
        self.try_note.setText(f"<span style='color:{colour}'>"
                              f"{'Your new intent' if new else 'An existing Banking77 intent'}"
                              f"</span> · team confidence {d.confidence:.0%}")
        self.try_note.setTextFormat(Qt.TextFormat.RichText)

    def _check(self):
        if self.model is None:
            return
        lines = [l.strip() for l in self.check_box.toPlainText().splitlines() if l.strip()]
        if not lines:
            self.check_out.setText("")
            return
        decisions = route_many(self.model, lines, threshold=self.engines.threshold("taught"))
        rows, hits = [], 0
        for d in decisions:
            new = d.intent in self.spec
            hits += new
            colour = theme.GREEN if new else theme.MUTED
            rows.append(f"<span style='color:{colour}'>●</span> <b>{html.escape(d.intent_label)}</b> "
                        f"<span style='color:{theme.MUTED}'>{d.confidence:.0%} · "
                        f"{html.escape(d.message)}</span>")
        self.check_out.setText(f"<b>{hits} of {len(lines)}</b> went to a taught intent "
                               f"(<span style='color:{theme.GREEN}'>●</span>):<br>" + "<br>".join(rows))
