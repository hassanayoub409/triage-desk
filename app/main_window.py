from PyQt6.QtWidgets import (QComboBox, QFrame, QHBoxLayout, QMainWindow, QTabWidget, QVBoxLayout,
                             QWidget)

from .engines import TAUGHT
from .inbox_tab import InboxTab
from .results_tab import ResultsTab
from .route_tab import RouteTab
from .teach_tab import TeachTab
from .widgets import label


class MainWindow(QMainWindow):
    def __init__(self, engines):
        super().__init__()
        self.engines = engines
        self.setWindowTitle("Triage Desk")
        self.resize(1320, 900)

        root = QWidget()
        root.setObjectName("Page")
        v = QVBoxLayout(root)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        header = QFrame()
        header.setObjectName("Header")
        h = QHBoxLayout(header)
        h.setContentsMargins(24, 16, 24, 8)
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(label("Triage Desk", "AppTitle"))
        titles.addWidget(label("Sends each customer-support message to the team that should answer it, "
                               "and flags the ones a person should read first.", "AppSubtitle"))
        h.addLayout(titles, 1)
        h.addWidget(label("Engine", "HeaderLabel"))
        self.engine = QComboBox()
        for k in engines.keys():
            self.engine.addItem(engines.labels[k], k)
        self.engine.setCurrentIndex(engines.keys().index(engines.default_key()))
        h.addWidget(self.engine)
        v.addWidget(header)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.route = RouteTab(engines, self.engine_key)
        self.inbox = InboxTab(engines, self.engine_key, lambda: self.route.threshold)
        self.teach = TeachTab(engines)
        self.results = ResultsTab(engines)
        for w, name in ((self.route, "Route a message"), (self.inbox, "Inbox"),
                        (self.teach, "Teach a new intent"), (self.results, "How well it works")):
            self.tabs.addTab(w, name)
        v.addWidget(self.tabs, 1)
        self.setCentralWidget(root)

        self.engine.currentIndexChanged.connect(self._engine_changed)
        self.route.threshold_changed.connect(lambda _: self.inbox.route_all())
        self.inbox.open_message.connect(self._open_in_route)
        self.teach.taught.connect(self._taught)
        self.route.engine_changed()

    def engine_key(self):
        return self.engine.currentData()

    def _engine_changed(self):
        self.route.engine_changed()
        self.inbox.route_all()

    def _open_in_route(self, text):
        self.tabs.setCurrentWidget(self.route)
        self.route.set_message(text)

    def _taught(self, model):
        self.engines.add_taught(model)
        if self.engine.findData(TAUGHT) < 0:
            self.engine.addItem(self.engines.labels[TAUGHT], TAUGHT)
        elif self.engine_key() == TAUGHT:
            self._engine_changed()
