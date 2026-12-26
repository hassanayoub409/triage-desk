"""Small reusable widgets."""
import html

from PyQt6.QtCore import QPoint, QRect, QSize, Qt
from PyQt6.QtGui import QColor, QFont, QPainter
from PyQt6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QLayout, QSizePolicy, QVBoxLayout,
                             QWidget)

from . import theme


def label(text="", name=None, wrap=False):
    w = QLabel(text)
    if name:
        w.setObjectName(name)
    w.setWordWrap(wrap)
    return w


def card(name="Card"):
    frame = QFrame()
    frame.setObjectName(name)
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(20, 18, 20, 18)
    lay.setSpacing(10)
    return frame, lay


def step_title(number, text):
    row = QHBoxLayout()
    row.setSpacing(10)
    badge = label(str(number), "StepBadge")
    badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
    row.addWidget(badge)
    row.addWidget(label(text, "StepTitle"))
    row.addStretch()
    return row


def section(text):
    return label(text.upper(), "SectionLabel")


class ConfidenceBar(QWidget):
    """Horizontal bar: green when the value clears the threshold, red otherwise,
    with a tick showing where the threshold sits."""

    def __init__(self, height=14):
        super().__init__()
        self.value, self.threshold = 0.0, None
        self.setFixedHeight(height + 6)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._h = height

    def set(self, value, threshold=None):
        self.value, self.threshold = value, threshold
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRect(0, 3, self.width() - 1, self._h)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.TRACK))
        p.drawRoundedRect(r, self._h / 2, self._h / 2)
        ok = self.threshold is None or self.value >= self.threshold
        p.setBrush(QColor(theme.GREEN if ok else theme.RED))
        w = max(int(r.width() * self.value), self._h if self.value > 0 else 0)
        p.drawRoundedRect(QRect(r.x(), r.y(), w, r.height()), self._h / 2, self._h / 2)
        if self.threshold is not None:
            x = int(r.width() * self.threshold)
            p.setBrush(QColor(theme.TEXT))
            p.drawRect(x - 1, 0, 3, self._h + 6)


class MiniBar(QWidget):
    def __init__(self, colour=theme.AMBER, height=8):
        super().__init__()
        self.value, self.colour = 0.0, colour
        self.setFixedHeight(height)
        self.setMinimumWidth(60)

    def set(self, value, colour=None):
        self.value = value
        if colour:
            self.colour = colour
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        h = self.height()
        p.setBrush(QColor(theme.TRACK))
        p.drawRoundedRect(0, 0, self.width(), h, h / 2, h / 2)
        p.setBrush(QColor(self.colour))
        p.drawRoundedRect(0, 0, max(int(self.width() * self.value), 2), h, h / 2, h / 2)


class ScoreRows(QWidget):
    """A list of 'name ..... bar  NN%' rows."""

    def __init__(self, rows=8, name_width=190):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self._rows = []
        for _ in range(rows):
            line = QHBoxLayout()
            name, bar, pct = QLabel(), MiniBar(), label("", "Small")
            name.setFixedWidth(name_width)
            pct.setFixedWidth(40)
            pct.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            line.addWidget(name)
            line.addWidget(bar, 1)
            line.addWidget(pct)
            lay.addLayout(line)
            self._rows.append((name, bar, pct))

    def set(self, items, highlight=None):
        """``items``: [(name, value)], best first."""
        for k, (name, bar, pct) in enumerate(self._rows):
            visible = k < len(items)
            for w in (name, bar, pct):
                w.setVisible(visible)
            if not visible:
                continue
            text, v = items[k]
            f = name.font()
            f.setBold(text == highlight)
            name.setFont(f)
            name.setText(text)
            name.setToolTip(text)
            bar.set(v, theme.AMBER if text == highlight else "#E8CF96")
            pct.setText(f"{v:.0%}")


def highlight_html(tokens):
    """Render the message's words, shaded by how much each one drove the decision."""
    if not tokens:
        return f"<span style='color:{theme.MUTED}'>No words yet.</span>"
    top = max([t.influence for t in tokens] + [1e-6])
    parts = []
    for t in tokens:
        w = html.escape(t.text)
        if not t.known:
            parts.append(f"<span style='color:#A3A79C; text-decoration:line-through'>{w}</span>")
        elif t.influence > max(0.02, 0.15 * top):
            a = 0.3 + 0.7 * min(t.influence / top, 1.0)
            parts.append(f"<span style='background-color: rgba(255,209,106,{a:.2f});"
                         f" font-weight:{700 if a > 0.6 else 400}'>&nbsp;{w}&nbsp;</span>")
        elif t.influence < -max(0.02, 0.15 * top):
            parts.append(f"<span style='color:{theme.RED}; text-decoration: underline'>{w}</span>")
        else:
            parts.append(w)
    return "<span style='font-size:16px; line-height:170%'>" + " ".join(parts) + "</span>"


LEGEND = (f"<span style='background-color:{theme.YELLOW}'>&nbsp;shaded&nbsp;</span> pushed it toward "
          f"this intent &nbsp;&nbsp; <span style='color:{theme.RED}; text-decoration:underline'>"
          f"underlined</span> pulled it away &nbsp;&nbsp; <span style='color:#A3A79C; "
          f"text-decoration:line-through'>struck</span> not in the vocabulary")


class FlowLayout(QLayout):
    """Lays widgets out left to right, wrapping onto new lines (for example chips)."""

    def __init__(self, parent=None, spacing=8):
        super().__init__(parent)
        self._items = []
        self._spacing = spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._layout(QRect(0, 0, width, 0), dry=True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._layout(rect, dry=False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        s = QSize()
        for it in self._items:
            s = s.expandedTo(it.minimumSize())
        return s

    def _layout(self, rect, dry):
        x, y, line_h = rect.x(), rect.y(), 0
        for it in self._items:
            hint = it.sizeHint()
            if x + hint.width() > rect.right() and line_h > 0:
                x, y = rect.x(), y + line_h + self._spacing
                line_h = 0
            if not dry:
                it.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + self._spacing
            line_h = max(line_h, hint.height())
        return y + line_h - rect.y()


def bold_font(size):
    f = QFont()
    f.setPointSize(size)
    f.setBold(True)
    return f
