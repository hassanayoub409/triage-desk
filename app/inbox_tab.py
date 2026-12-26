"""Tab 2: route a whole inbox (CSV) at once."""
import csv

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (QApplication, QComboBox, QFileDialog, QHBoxLayout, QHeaderView,
                             QMessageBox, QPushButton, QTableWidget, QTableWidgetItem,
                             QVBoxLayout, QWidget)

from triage import paths
from triage.queues import QUEUES, URGENT, queue_of
from triage.router import route_many

from . import theme
from .widgets import card, label, step_title

ALL, HUMAN, URGENT_ONLY = "All messages", "Needs a person", "Urgent only"


class InboxTab(QWidget):
    open_message = pyqtSignal(str)

    def __init__(self, engines, engine_key_fn, threshold_fn):
        super().__init__()
        self.setObjectName("Page")
        self.engines, self.engine_key, self.threshold = engines, engine_key_fn, threshold_fn
        self.messages, self.truth, self.decisions = [], [], []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 20, 24, 20)
        c, lay = card()
        lay.addLayout(step_title(1, "Load an inbox"))
        lay.addWidget(label("A CSV with one message per row (first column, or a column called "
                            "“message”). An optional “true_intent” column lets the app score itself.",
                            "Small", wrap=True))
        bar = QHBoxLayout()
        sample = QPushButton("Load sample inbox (60 messages)")
        sample.setObjectName("Primary")
        sample.clicked.connect(self.load_sample)
        open_btn = QPushButton("Open CSV…")
        open_btn.clicked.connect(self.open_csv)
        self.export_btn = QPushButton("Export routed CSV…")
        self.export_btn.clicked.connect(self.export_csv)
        self.export_btn.setEnabled(False)
        self.filter = QComboBox()
        self.filter.addItems([ALL, HUMAN, URGENT_ONLY] + list(QUEUES))
        self.filter.currentTextChanged.connect(self._fill_table)
        for w in (sample, open_btn, self.export_btn):
            bar.addWidget(w)
        bar.addStretch()
        bar.addWidget(label("Show:", "Small"))
        bar.addWidget(self.filter)
        lay.addLayout(bar)
        outer.addWidget(c)

        c2, lay2 = card()
        lay2.addLayout(step_title(2, "Routed inbox"))
        self.summary = label("No inbox loaded yet.", "Muted", wrap=True)
        self.summary.setTextFormat(Qt.TextFormat.RichText)
        lay2.addWidget(self.summary)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Status", "Message", "Team", "Intent", "Confidence"])
        h = self.table.horizontalHeader()
        v = self.table.verticalHeader()
        assert h is not None and v is not None
        h.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for col, w in ((0, 130), (2, 190), (3, 250), (4, 100)):
            h.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed)
            self.table.setColumnWidth(col, w)
        v.setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(False)
        self.table.cellDoubleClicked.connect(self._open_row)
        lay2.addWidget(self.table, 1)
        lay2.addWidget(label("Double-click a row to see the explanation in “Route a message”.", "Small"))
        outer.addWidget(c2, 1)

    # ---- loading ----------------------------------------------------------
    def load_sample(self):
        self._load(paths.SAMPLE_INBOX)

    def open_csv(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open inbox", str(paths.DATA_DIR), "CSV (*.csv)")
        if path:
            self._load(path)

    def _load(self, path):
        try:
            with open(path, newline="", encoding="utf8") as f:
                rows = list(csv.reader(f))
        except (OSError, UnicodeDecodeError) as e:
            QMessageBox.warning(self, "Could not read file", str(e))
            return
        if not rows:
            return
        header = [h.strip().lower() for h in rows[0]]
        has_header = "message" in header or "text" in header
        col = header.index("message") if "message" in header else (
            header.index("text") if "text" in header else 0)
        tcol = header.index("true_intent") if has_header and "true_intent" in header else None
        body = rows[1:] if has_header else rows
        body = [r for r in body if len(r) > col and r[col].strip()]
        self.messages = [r[col].strip() for r in body]
        self.truth = [r[tcol] for r in body] if tcol is not None else []
        self.route_all()

    def route_all(self):
        if not self.messages:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            model = self.engines.models[self.engine_key()]
            self.decisions = route_many(model, self.messages, threshold=self.threshold())
        finally:
            QApplication.restoreOverrideCursor()
        self.export_btn.setEnabled(True)
        self._summarise()
        self._fill_table()

    def _summarise(self):
        n = len(self.decisions)
        human = sum(d.needs_human for d in self.decisions)
        urgent = sum(d.queue in URGENT for d in self.decisions)
        parts = [f"<b>{n}</b> messages", f"<b style='color:{theme.GREEN}'>{n - human}</b> auto-routed",
                 f"<b style='color:{theme.RED}'>{human}</b> for a person",
                 f"<b style='color:{theme.RED}'>{urgent}</b> urgent"]
        if self.truth:
            ok = sum(d.queue == queue_of(t) for d, t in zip(self.decisions, self.truth))
            auto = [(d, t) for d, t in zip(self.decisions, self.truth) if not d.needs_human]
            ok_auto = sum(d.queue == queue_of(t) for d, t in auto)
            parts.append(f"right team for <b>{ok}/{n}</b> ({ok / n:.0%})")
            if auto:
                parts.append(f"<b>{ok_auto}/{len(auto)}</b> ({ok_auto / len(auto):.0%}) of the auto-routed ones")
        counts = {}
        for d in self.decisions:
            counts[d.queue] = counts.get(d.queue, 0) + 1
        teams = "  ·  ".join(f"{q} {c}" for q, c in sorted(counts.items(), key=lambda kv: -kv[1]))
        self.summary.setText("  ·  ".join(parts) + f"<br><span style='color:{theme.MUTED}'>{teams}</span>")

    def _fill_table(self, *_):
        f = self.filter.currentText()
        rows = []
        for i, d in enumerate(self.decisions):
            if (f == HUMAN and not d.needs_human) or (f == URGENT_ONLY and d.queue not in URGENT) \
                    or (f not in (ALL, HUMAN, URGENT_ONLY) and d.queue != f):
                continue
            rows.append(i)
        self.table.setRowCount(len(rows))
        for r, i in enumerate(rows):
            d = self.decisions[i]
            if d.queue in URGENT:
                status, colour = "● Urgent", theme.RED
            elif d.needs_human:
                status, colour = "● To a person", theme.RED
            else:
                status, colour = "● Auto-routed", theme.GREEN
            wrong = bool(self.truth) and d.queue != queue_of(self.truth[i])
            cells = [status, d.message, d.queue, d.intent_label, f"{d.confidence:.0%}"]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, i)
                if c == 0:
                    item.setForeground(QColor(colour))
                if c == 2 and wrong:
                    item.setForeground(QColor(theme.RED))
                    item.setToolTip(f"Correct team: {queue_of(self.truth[i])}")
                if c in (1, 3):
                    item.setToolTip(text)
                self.table.setItem(r, c, item)
        self.table.resizeRowsToContents()

    def _open_row(self, row, *_):
        item = self.table.item(row, 0)
        if item is not None:
            self.open_message.emit(self.decisions[item.data(Qt.ItemDataRole.UserRole)].message)

    def export_csv(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export routed inbox", "routed_inbox.csv",
                                              "CSV (*.csv)")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf8") as f:
            w = csv.writer(f)
            w.writerow(["message", "team", "intent", "confidence", "needs_person", "urgent"])
            for d in self.decisions:
                w.writerow([d.message, d.queue, d.intent, f"{d.confidence:.3f}",
                            int(d.needs_human), int(d.queue in URGENT)])
