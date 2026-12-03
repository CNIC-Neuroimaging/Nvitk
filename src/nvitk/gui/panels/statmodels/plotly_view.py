"""
Interactive plot surface: a Plotly figure embedded in a Qt web view.

Description
-----------
Matplotlib renders a picture; reading a value off it means squinting at an axis. These plots are
about *which subject* and *what number*, so the figure has to answer questions on hover: this point
is subject ``sub-0142``'s left MCA at 146 mL/min, this line has slope -0.31 per year, this marginal
mean is 0.82 ± 0.04.

Embedding
---------
Plotly emits HTML plus a ~4.7 MB JavaScript bundle. Inlining that per figure would push megabytes
through the web view on every redraw, and Qt's ``setHtml`` caps at 2 MB regardless. Instead the
bundle is written **once** into a per-session directory and each figure is a small HTML file loaded
from a local URL beside it.

Static export still goes through Kaleido, so *Export PNG* produces the same figure as a file.

Without a web engine
--------------------
Conda-forge's ``pyqt6-webengine`` trails ``qt6-main``, so an environment with pinned Qt may not be
able to install it at all. The figure is then written exactly as above and the pane offers *Open in
browser* instead of embedding it: the same HTML, hover and zoom, in the system browser. It never
opens a browser by itself, because every redraw (a legend toggle, a new fit) would add a tab.
"""

from __future__ import annotations

# Dependencies
from html import escape as _escape_html
import tempfile
import uuid
from pathlib import Path
from typing import Any

from qtpy.QtCore import QUrl
from qtpy.QtGui import QDesktopServices
from qtpy.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from nvitk.core.logger import Logger

from .theme import COLOR_ERROR, muted_label_style

log = Logger()

#: Where the shared plotly bundle and the per-figure HTML files live for this session.
_ASSET_DIR: Path | None = None

#: Whether ``QtWebEngineWidgets`` imports in this process; ``None`` until first asked.
_WEBENGINE_OK: bool | None = None


def prepare_webengine() -> bool:
    """
    Make Qt ready to host a web view. **Call before constructing the QApplication.**

    Qt refuses to import ``QtWebEngineWidgets`` once a ``QCoreApplication`` exists unless
    ``AA_ShareOpenGLContexts`` was set first: the web engine needs a shared GL context, and that
    can only be arranged before the application object is built. Since the Statmodels window is
    created long after the app starts, the flag has to be set in the entry point rather than here.

    Returns ``True`` when the web engine is usable. Never raises: a missing web engine degrades the
    plots, it does not stop the application from starting.
    """
    try:
        from qtpy.QtCore import Qt
        from qtpy.QtWidgets import QApplication

        if QApplication.instance() is None:
            QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)
        # Importing before the application exists is what registers the engine.
        import qtpy.QtWebEngineWidgets  # noqa: F401

        return True
    except Exception as exc:
        log.debug("QtWebEngine is not available: %s", exc)
        return False


def webengine_available() -> bool:
    """
    Whether figures can be embedded in a web view in this process.

    Cached: the answer cannot change once the application exists (Qt only registers the engine
    when it is imported before the ``QApplication``, see :func:`prepare_webengine`).
    """
    global _WEBENGINE_OK
    if _WEBENGINE_OK is None:
        try:
            from qtpy.QtWebEngineWidgets import QWebEngineView  # noqa: F401

            _WEBENGINE_OK = True
        except Exception as exc:
            log.debug("Interactive plots will open in the browser: %s", exc)
            _WEBENGINE_OK = False
    return _WEBENGINE_OK


def _conda_managed_qt() -> bool:
    """Whether PyQt6 in this interpreter comes from a conda package rather than a PyPI wheel."""
    import sys

    meta = Path(sys.prefix) / "conda-meta"
    return meta.is_dir() and any(meta.glob("pyqt6-[0-9]*.json"))


def webengine_install_hint() -> str:
    """
    How to get Qt's web engine *in this environment*, without breaking its Qt.

    A plain ``pip install PyQt6-WebEngine`` is only safe where PyQt6 itself came from PyPI. In a
    conda environment it pulls a newer PyQt6 and a bundled Qt as dependencies over conda's
    ``pyqt6``, and the two Qt builds then collide at import (``libQt6DBus.so.6: undefined symbol
    ...``), so nothing Qt starts at all. There the engine has to come from conda-forge, matched to
    the environment's ``qt6-main``.
    """
    if _conda_managed_qt():
        return (
            "Embedding interactive plots needs Qt's web engine, which this conda environment does "
            "not have, so they open in the web browser instead. Static figures work as usual.\n"
            "Do not pip-install PyQt6-WebEngine here: it replaces conda's PyQt6 and Qt, and the "
            "application then fails to start. Install the conda-forge packages matching the "
            "environment's qt6-main instead:\n"
            "    conda install -c conda-forge pyqt6-webengine qt6-webengine\n"
            "(if that conflicts with pinned packages, the environment recipe has to be updated), "
            "then relaunch — the engine is initialised before the application window is created."
        )
    return (
        "Embedding interactive plots needs Qt's web engine (until then they open in the web "
        "browser). Install it with:\n"
        "    pip install PyQt6-WebEngine\n"
        "and relaunch — it has to be initialised before the application window is created."
    )


def asset_dir() -> Path:
    """
    Session-scoped directory holding ``plotly.min.js`` and the rendered figures.

    One directory for the whole session so the bundle is written once; the OS reclaims it, and
    nothing here is worth persisting between runs.
    """
    global _ASSET_DIR
    if _ASSET_DIR is None or not _ASSET_DIR.exists():
        _ASSET_DIR = Path(tempfile.mkdtemp(prefix="nvitk-statmodels-plots-"))
        log.debug("Plotly asset directory: %s", _ASSET_DIR)
    return _ASSET_DIR


class PlotlyView(QWidget):
    """
    Host for one interactive figure.

    Mirrors the matplotlib canvas host it replaces (:meth:`show_figure`, :meth:`show_error`,
    :meth:`clear`, :meth:`save_figure`), so the plot pane does not need to know which backend drew
    what. Plotly owns zoom, pan and the mode bar, which is why this has no axis-limit sliders.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the web view and its placeholder."""
        super().__init__(parent)
        self._figure: Any = None
        self._view: Any = None
        self._html_path: Path | None = None
        self._browser_panel: QWidget | None = None
        # Files a browser tab may still be showing: kept on redraw so reloading that tab works.
        self._opened: set[Path] = set()

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._placeholder = QLabel("Interactive plots appear here after fitting.")
        self._placeholder.setWordWrap(True)
        self._placeholder.setStyleSheet(muted_label_style())
        self._layout.addWidget(self._placeholder)

    # construction
    def _ensure_view(self) -> Any:
        """
        Create the web view on first use: it is expensive, and many sessions never plot.

        Returns ``None`` when Qt has no web engine; the caller then hands the file to the browser
        panel instead.
        """
        if self._view is not None:
            return self._view
        if not webengine_available():
            return None
        from qtpy.QtWebEngineWidgets import QWebEngineView

        self._placeholder.setVisible(False)
        self._view = QWebEngineView(self)
        self._layout.addWidget(self._view, stretch=1)
        return self._view

    def _ensure_browser_panel(self) -> QWidget:
        """The stand-in for the web view: what is ready, and a button to open it."""
        if self._browser_panel is not None:
            return self._browser_panel
        panel = QWidget(self)
        box = QVBoxLayout(panel)
        box.setContentsMargins(12, 12, 12, 12)
        self._browser_title = QLabel()
        self._browser_title.setWordWrap(True)
        box.addWidget(self._browser_title)
        row = QHBoxLayout()
        self._btn_browser = QPushButton("Open in browser")
        self._btn_browser.setToolTip("Open this figure, with hover and zoom, in the web browser.")
        self._btn_browser.clicked.connect(self.open_in_browser)
        row.addWidget(self._btn_browser)
        row.addStretch(1)
        box.addLayout(row)
        note = QLabel(
            "Qt's web engine is not installed in this environment, so interactive plots cannot be "
            "embedded here. Export saves the figure as an image as usual."
        )
        note.setWordWrap(True)
        note.setStyleSheet(muted_label_style())
        note.setToolTip(webengine_install_hint())
        box.addWidget(note)
        box.addStretch(1)
        self._layout.addWidget(panel, stretch=1)
        self._browser_panel = panel
        return panel

    def _present(self, path: Path, title: str) -> None:
        """Show the rendered file: in the web view when there is one, else behind the button."""
        view = self._ensure_view()
        if view is not None:
            view.load(QUrl.fromLocalFile(str(path)))
            view.setVisible(True)
            return
        panel = self._ensure_browser_panel()
        self._placeholder.setVisible(False)
        self._browser_title.setText(
            f"Interactive plot ready: <b>{_escape_html(title)}</b>"
            if title
            else "Interactive plot ready."
        )
        panel.setVisible(True)

    def open_in_browser(self) -> bool:
        """Open the current figure's HTML in the system browser. Returns whether it launched."""
        path = self._html_path
        if path is None or not path.exists():
            return False
        self._opened.add(path)
        url = QUrl.fromLocalFile(str(path))
        if QDesktopServices.openUrl(url):
            return True
        import webbrowser

        try:
            return bool(webbrowser.open(path.as_uri()))
        except Exception as exc:
            log.warning("Could not open the plot in a browser (%s); it is at %s", exc, path)
            return False

    def html_path(self) -> Path | None:
        """The HTML file of the displayed figure, or ``None``."""
        return self._html_path

    # figure
    def show_figure(self, figure: Any) -> None:
        """Render *figure* (a ``plotly.graph_objects.Figure``) into the view."""
        import plotly.io as pio

        self._figure = figure
        directory = asset_dir()
        # A fresh filename per redraw: the web view caches aggressively, and reusing one path
        # shows the previous figure until something forces a reload.
        path = directory / f"figure-{uuid.uuid4().hex}.html"
        pio.write_html(
            figure,
            file=str(path),
            include_plotlyjs="directory",
            full_html=True,
            config={
                "displaylogo": False,
                "responsive": True,
                "scrollZoom": True,
                "toImageButtonOptions": {"format": "png", "scale": 2},
            },
        )
        self._discard_previous()
        self._html_path = path
        self._present(path, _figure_title(figure))

    def show_html(self, html: str, *, source: Any = None) -> None:
        """Render a self-contained HTML document into the view.

        Nilearn's interactive views (``view_img_on_surf``, ``view_img``) are ``HTMLDocument``
        objects, not Plotly figures: they carry their own bundled JS and are handed here as a
        finished document. Everything else about hosting them is identical to a Plotly figure, so
        this shares the uuid-per-redraw discipline: the web view caches aggressively and reusing
        one path leaves the previous figure on screen.

        *source* is stashed as the "figure" so :meth:`has_figure` and the pane's Export button
        behave; note that :meth:`save_figure` cannot render it (Kaleido only speaks Plotly).
        """
        path = asset_dir() / f"figure-{uuid.uuid4().hex}.html"
        path.write_text(html, encoding="utf-8")
        self._discard_previous()
        self._figure = source
        self._html_path = path
        self._present(path, "")

    def _discard_previous(self) -> None:
        """Delete the previously rendered HTML; the shared JS bundle stays."""
        if self._html_path is None:
            return
        if self._html_path in self._opened:
            # A browser tab is showing it; deleting would break that tab's reload.
            self._html_path = None
            return
        try:
            self._html_path.unlink(missing_ok=True)
        except OSError as exc:
            log.debug("Could not remove the previous figure file: %s", exc)
        self._html_path = None

    def clear(self) -> None:
        """Drop the current figure and go back to the placeholder."""
        self._discard_previous()
        self._figure = None
        if self._view is not None:
            self._view.setVisible(False)
        if self._browser_panel is not None:
            self._browser_panel.setVisible(False)
        self._placeholder.setText("Interactive plots appear here after fitting.")
        self._placeholder.setStyleSheet(muted_label_style())
        self._placeholder.setVisible(True)

    def show_error(self, message: str) -> None:
        """Replace the figure with an error message."""
        self.clear()
        self._placeholder.setText(message)
        self._placeholder.setStyleSheet(f"color: {COLOR_ERROR}; font-weight: normal;")

    def has_figure(self) -> bool:
        """Whether a figure is currently displayed."""
        return self._figure is not None

    def figure(self) -> Any:
        """The displayed figure, or ``None``."""
        return self._figure

    def save_figure(self, path: Any, *, scale: float = 2.0) -> Path:
        """
        Write the displayed figure to an image file, through Kaleido.

        The interactive state a user set in the browser (a zoom, a hidden trace) lives in the web
        view, not in the Python figure, so the export is the figure **as drawn**, not as currently
        panned. Use the mode bar's own camera button to capture the on-screen state instead.

        Raises
        ------
        RuntimeError
            When nothing is displayed, or Kaleido is not installed.
        """
        if self._figure is None:
            raise RuntimeError("There is no plot to export — fit a model first.")
        if not hasattr(self._figure, "write_image"):
            raise RuntimeError(
                "This view is a self-contained HTML document, not a Plotly figure, so there is "
                "nothing for Kaleido to render. Use the browser's own screenshot, or switch "
                "Interactive off to export the static figure."
            )
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._figure.write_image(str(out), scale=scale)
        except Exception as exc:
            raise RuntimeError(
                f"Could not write the image ({exc}). Static export needs Kaleido: "
                f"pip install kaleido"
            ) from exc
        return out

    def set_legend_visible(self, visible: bool) -> None:
        """Show or hide the legend, re-rendering in place."""
        if self._figure is None or not hasattr(self._figure, "update_layout"):
            return
        self._figure.update_layout(showlegend=bool(visible))
        self.show_figure(self._figure)


def _figure_title(figure: Any) -> str:
    """The figure's own title as plain text, or ``""``."""
    import re

    try:
        text = figure.layout.title.text or ""
    except Exception:
        return ""
    # Plotly titles may carry <br>/<b>/<sup> markup; the label shows the first line, plain.
    first = re.split(r"<br\s*/?>", str(text), maxsplit=1, flags=re.IGNORECASE)[0]
    return " ".join(re.sub(r"<[^>]+>", "", first).split())


__all__ = ["PlotlyView", "asset_dir", "webengine_available"]
