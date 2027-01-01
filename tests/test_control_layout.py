import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QScrollArea
from strainx.ui.wizard import Wizard


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("STRAINX_SETTINGS_PATH", str(tmp_path / "settings.json"))
    app = QApplication.instance() or QApplication([])
    wizard = Wizard()
    wizard.resize(1200, 720)
    wizard.show()
    app.processEvents()
    yield wizard
    wizard.close()
    app.processEvents()


def click(widget):
    QTest.mouseClick(widget, Qt.MouseButton.LeftButton)
    QApplication.processEvents()


def test_analysis_controls_restore_without_changing_run(window):
    page = window._analysis
    window._stack.setCurrentWidget(page)
    click(page._log_toggle)
    page._log.appendPlainText("Frame 12")
    page._process_pbar.setValue(37)
    button = page._controls_toggle
    anchor = button.mapTo(window, button.rect().center())
    height = page._preview_lbl.height()
    for _ in range(4):
        click(button)
        assert button.text() == "Show controls"
        assert not page._log.isVisible() and page._cancel_btn.isVisible()
        assert page._preview_lbl.height() > height
        assert anchor == button.mapTo(window, button.rect().center())
        click(page._preview_lbl)
        QTest.keyClick(button, Qt.Key.Key_Backspace)
        assert button.isChecked()
        click(button)
        assert page._log.isVisible() and page._log.toPlainText() == "Frame 12"
        assert page._process_pbar.value() == 37
    click(button)
    page.on_before_show()
    assert not button.isChecked() and not page._log_toggle.isChecked()


def test_hidden_marker_tool_is_inert(window):
    page = window._results
    window._stack.setCurrentWidget(page)
    page._streak_chk.setChecked(True)
    page._place_btn.setChecked(True)
    page._canvas.set_markers([(4, 5)])
    page._canvas.select_marker(0)
    click(page._controls_toggle)
    assert not page._canvas._marker_mode
    QTest.keyClick(page._canvas, Qt.Key.Key_Backspace)
    assert page._canvas.markers == [(4, 5)]
    click(page._controls_toggle)
    assert page._canvas._marker_mode
    assert all(p.isVisible() for p in page._control_panels)


def test_sweep_restores_selected_panels(window):
    page = window._parametric_results
    window._stack.setCurrentWidget(page)
    for collapsed in (True, False):
        page._sidebar_toggle.setChecked(collapsed)
        page._plot_toggle.setChecked(collapsed)
        click(page._controls_toggle)
        assert page._sidebar.isHidden()
        click(page._controls_toggle)
        assert page._sidebar.isHidden() == collapsed
        assert page._graph_area.isHidden() == collapsed
    page._columns.lineEdit().selectAll()
    QTest.keyClick(page._columns.lineEdit(), Qt.Key.Key_Backspace)
    assert not page._controls_toggle.isChecked()


def test_control_widths(window):
    window.analysis_mode = "parametric"
    window._params.on_enter()
    window._params._advanced.setChecked(True)
    window._results._display_btn.setChecked(True)
    window._parametric_results._display_btn.setChecked(True)
    window._results._streak_chk.setChecked(True)
    window._results._scale_manual_rb.setChecked(True)
    window._parametric_results._manual_scale.setChecked(True)
    for index in range(window._stack.count()):
        window._stack.setCurrentIndex(index)
        page = window._stack.currentWidget()
        for width, height in [(1200, 720), (1440, 900), (1920, 1080)]:
            window.resize(width, height)
            QApplication.processEvents()
            assert page.minimumSizeHint().width() <= width, index
            for area in page.findChildren(QScrollArea):
                if area.isVisible() and area.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff:
                    assert area.horizontalScrollBar().maximum() == 0, index
