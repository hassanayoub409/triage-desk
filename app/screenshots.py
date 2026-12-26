"""Renders each tab in a representative state and saves it as a PNG (for the README)."""
from pathlib import Path


def capture(app, win, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    win.resize(1320, 900)
    win.show()

    def settle():
        for _ in range(5):
            app.processEvents()

    def shot(name):
        settle()
        win.grab().save(str(out / name))
        print("saved", out / name)

    win.tabs.setCurrentWidget(win.route)
    win.route.set_message("I ordered my card two weeks ago and it still hasn't arrived")
    shot("route.png")
    win.route.set_message("There's a payment on my statement I never made")
    shot("route_urgent.png")

    win.tabs.setCurrentWidget(win.inbox)
    win.inbox.load_sample()
    shot("inbox.png")

    win.tabs.setCurrentWidget(win.teach)
    win.teach.start()
    while win.teach.model is None:  # training runs on a worker thread
        app.processEvents()
    shot("teach.png")

    win.tabs.setCurrentWidget(win.results)
    shot("results.png")
    # The results tab scrolls; also save its whole page.
    from PyQt6.QtWidgets import QScrollArea
    page = win.results.findChild(QScrollArea).widget()
    page.resize(page.width(), page.sizeHint().height())
    settle()
    page.grab().save(str(out / "results_full.png"))
    print("saved", out / "results_full.png")
    win.close()
