"""
analysis_page.py — Step 5: Live progress during DIC analysis.
"""
from __future__ import annotations
from strainx.ui.theme import WARNING_STYLE
import queue
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING, Optional
import numpy as np
from PyQt6.QtCore import Qt, QTimer, pyqtSlot
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QProgressBar, QFrame, QSizePolicy, QPlainTextEdit,
)

from strainx.ui.theme import (
    C_ACCENT, C_BORDER, C_CARD, C_DANGER, C_SUCCESS,
    C_SURFACE, C_TEXT, C_TEXT2,
)


if TYPE_CHECKING:
    from strainx.ui.wizard import Wizard




# ---------------------------------------------------------------------------
# Analysis page
# ---------------------------------------------------------------------------

class _FramePreview(QLabel):
    """Rescale a cached frame on layout changes without reading the source again."""
    _source = None

    def show_frame(self, pixmap):
        self._source = pixmap
        self._fit()

    def clear(self):
        self._source = None
        super().clear()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def _fit(self):
        if self._source is not None and self.width() > 2 and self.height() > 2:
            self.setPixmap(self._source.scaled(
                self.width() - 2, self.height() - 2,
                Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))


class AnalysisPage(QWidget):
    """Step 5 — runs DIC in background, shows live progress."""

    def __init__(self, wizard: "Wizard") -> None:
        super().__init__()
        self._wizard = wizard
        self._worker = None
        self._thread: Optional[threading.Thread] = None
        self._progress_queue: queue.SimpleQueue[tuple[float, float, str]] = (
            queue.SimpleQueue())
        self._worker_error: Optional[str] = None
        self._stop_requested = False
        self._sweep_process = None
        self._worker_poll = QTimer(self)
        self._worker_poll.setInterval(30)
        self._worker_poll.timeout.connect(self._poll_worker)
        self._t_start = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._tick_elapsed)
        self._last_thumb_idx = -1   # tracks len(results) to redraw on new result
        self._last_shown_frame = -1  # tracks frame number from progress msg
        self._last_log_message = ""
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Top bar ───────────────────────────────────────────────────
        top = QWidget()
        top.setObjectName("analysisTopBar")
        top.setFixedHeight(52)
        top.setStyleSheet(
            f"QWidget#analysisTopBar{{background:{C_SURFACE};"
            f"border-bottom:1px solid {C_BORDER};}}")
        top_lay = QHBoxLayout(top)
        top_lay.setContentsMargins(20, 0, 20, 0)

        self._title = QLabel("Correlation in progress")
        self._title.setStyleSheet(f"color:{C_TEXT}; font-size:13px; font-weight:600;")
        top_lay.addWidget(self._title)
        top_lay.addStretch()
        from strainx.ui.components import ControlsToggle
        self._controls_toggle = ControlsToggle(self._set_controls_hidden)
        top_lay.setSpacing(8)
        top_lay.addWidget(self._controls_toggle)
        root.addWidget(top)

        # ── Body ──────────────────────────────────────────────────────
        body = QWidget()
        body_lay = QVBoxLayout(body)
        body_lay.setContentsMargins(20, 16, 20, 16)

        # Frame preview
        self._preview_lbl = _FramePreview()
        self._preview_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview_lbl.setMinimumHeight(96)
        self._preview_lbl.setSizePolicy(QSizePolicy.Policy.Ignored,
                                        QSizePolicy.Policy.Ignored)
        self._preview_lbl.setStyleSheet(
            f"background:{C_CARD}; border:1px solid {C_BORDER}; "
            f"border-radius:3px; color:{C_TEXT2}; font-size:13px;"
        )
        self._preview_lbl.setText("Preparing…")
        body_lay.addWidget(self._preview_lbl, 1)

        # (Frame label removed as per request)
        self._frame_lbl = None

        # A single overall progress indicator. Showing overall and active-case
        # bars together was ambiguous during ordinary analysis, where both
        # represented the same work.
        self._process_pbar = self._make_progress_bar(C_ACCENT)
        body_lay.setSpacing(12)
        body_lay.addWidget(self._process_pbar)

        self._log_toggle = QPushButton("Show logs")
        self._log_toggle.setCheckable(True)
        self._log_toggle.setFixedSize(108, 32)
        self._log_toggle.toggled.connect(self._toggle_log)
        top_lay.insertWidget(top_lay.count() - 1, self._log_toggle)
        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumBlockCount(200)
        self._log.setFixedHeight(150)
        self._log.setVisible(False)
        self._log.setStyleSheet(
            f"QPlainTextEdit {{ background:{C_CARD}; color:{C_TEXT2}; "
            f"border:1px solid {C_BORDER}; border-radius:3px; "
            "font-family:Consolas,monospace; font-size:10px; padding:5px; }")
        body_lay.addWidget(self._log)

        # Status text
        self._status_lbl = QLabel("Initialising…")
        self._status_lbl.setStyleSheet(f"color:{C_TEXT2}; font-size:12px;")
        self._status_lbl.setWordWrap(True)
        self._status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        body_lay.addWidget(self._status_lbl)

        # Stats row
        stats_row = QHBoxLayout()
        stats_row.setSpacing(12)
        stats_row.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._elapsed_lbl  = _stat_label("Elapsed", "0:00")
        self._frames_lbl   = _stat_label("Frames",  "0 / 0")

        self._eta = _stat_label("Est. remaining", "—")
        for w in (self._elapsed_lbl, self._eta, self._frames_lbl):
            stats_row.addWidget(w)

        body_lay.addLayout(stats_row)
        root.addWidget(body, 1)

        # ── Footer ────────────────────────────────────────────────────
        footer = QWidget()
        footer.setObjectName("analysisFooter")
        footer.setFixedHeight(58)
        footer.setStyleSheet(
            f"QWidget#analysisFooter{{background:{C_SURFACE};"
            f"border-top:1px solid {C_BORDER};}}")
        foot_lay = QHBoxLayout(footer)
        foot_lay.setContentsMargins(20, 0, 20, 0)
        foot_lay.setSpacing(10)

        self._back_btn = QPushButton("← Back to parameters")
        self._back_btn.setFixedHeight(36)
        self._back_btn.setVisible(False)
        self._back_btn.clicked.connect(self._go_back_to_params)
        foot_lay.addWidget(self._back_btn)

        foot_lay.addStretch()

        self._retry_btn = QPushButton("Retry")
        self._retry_btn.setProperty("class", "accent")
        self._retry_btn.setFixedHeight(36)
        self._retry_btn.setMinimumWidth(110)
        self._retry_btn.setVisible(False)
        self._retry_btn.clicked.connect(self._retry)
        foot_lay.addWidget(self._retry_btn)

        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setProperty("class", "danger")
        self._cancel_btn.setFixedHeight(36)
        self._cancel_btn.setMinimumWidth(110)
        self._cancel_btn.clicked.connect(self._cancel)
        foot_lay.addWidget(self._cancel_btn)

        root.addWidget(footer)

    def _set_controls_hidden(self, hidden):
        for widget in (self._log_toggle, self._elapsed_lbl, self._eta, self._frames_lbl):
            widget.setVisible(not hidden)
        self._log.setVisible(not hidden and self._log_toggle.isChecked())

    def _retry(self) -> None:
        if not self.is_running():
            self.on_before_show()
            self.on_enter()


    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _go_back_to_params(self) -> None:
        if self.is_running():
            return
        go_params = getattr(self._wizard, "go_params", None)
        if callable(go_params):
            go_params()

    # ------------------------------------------------------------------
    def on_before_show(self) -> None:
        """Blank the previous run's log, thumbnail and progress before showing."""
        try:
            self._controls_toggle.setChecked(False)
            self._process_pbar.setValue(0)
            self._log.clear()
            self._last_log_message = ""
            self._log_toggle.setChecked(False)
            self._status_lbl.setStyleSheet(f"color:{C_TEXT2}; font-size:12px;")
            self._status_lbl.setText("Initialising…")
            self._elapsed_lbl.findChild(QLabel, "value").setText("0:00")
            self._frames_lbl.findChild(QLabel, "value").setText("0 / 0")
            self._back_btn.setVisible(False)
            self._retry_btn.setVisible(False)
            self._cancel_btn.setVisible(True)
            self._cancel_btn.setEnabled(True)
            self._last_thumb_idx = -1
            self._last_shown_frame = -1
            self._eta.findChild(QLabel, "value").setText("—")
            self._preview_lbl.clear()
            self._preview_lbl.setText("Preparing…")
            self._current_thumb_array = None
            if hasattr(self, "_canvas"):
                self._canvas.clear_result_overlay()
                self._canvas.set_streaklines(None)
        except Exception:
            pass

    def on_enter(self) -> None:
        """Start the DIC analysis thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._process_pbar.setValue(0)
        self._last_log_message = ""
        self._status_lbl.setStyleSheet(f"color:{C_TEXT2}; font-size:12px;")
        self._status_lbl.setText("Starting…")
        self._elapsed_lbl.findChild(QLabel, "value").setText("0:00")
        self._frames_lbl.findChild(QLabel, "value").setText("0 / 0")
        self._back_btn.setVisible(False)
        self._retry_btn.setVisible(False)
        self._cancel_btn.setVisible(True)
        self._cancel_btn.setEnabled(True)
        self._last_thumb_idx = -1
        self._last_shown_frame = -1
        self._worker_error = None
        self._stop_requested = False
        self._progress_queue = queue.SimpleQueue()
        self._eta.findChild(QLabel, "value").setText("—")
        self._t_start = time.perf_counter()
        self._timer.start()

        analysis = self._wizard.analysis
        seed_xy = getattr(self._wizard, "seed_xy", None)
        use_gpu = getattr(self._wizard, "use_gpu", False)
        parametric = getattr(self._wizard, "analysis_mode", None) == "parametric"
        self._title.setText(
            "Parameter sweep in progress" if parametric
            else "Correlation in progress")
        self._frames_lbl.findChild(QLabel, "title").setText(
            "CONFIGURATIONS" if parametric else "FRAMES")

        # The worker makes no Qt calls. A GUI-owned timer drains its thread-safe
        # queue and detects completion, so navigation can never depend on a Qt
        # timer or signal accidentally dispatched from the Python worker thread.
        self._thread = threading.Thread(
            target=self._run_analysis,
            args=(analysis, seed_xy, use_gpu),
            name="strainX-analysis",
            daemon=True,
        )
        self._worker_poll.start()
        self._thread.start()
        sync_stepper = getattr(self._wizard, "sync_stepper", None)
        if callable(sync_stepper):
            sync_stepper()

    def _run_analysis(self, analysis, seed_xy, use_gpu: bool) -> None:
        try:
            if getattr(self._wizard, "analysis_mode", None) == "parametric":
                self._run_parametric_analysis(analysis, use_gpu)
                return
            if use_gpu:
                from strainx.core.cuda_native import native_cuda_available
                use_gpu = (getattr(analysis.params, "shape_order", 1) == 1
                           and native_cuda_available())
            analysis.run(
                progress_cb=lambda f, m: self._progress_queue.put(
                    (float(f), float(f), str(m))),
                seed_xy=seed_xy,
                use_gpu=use_gpu,
            )
        except BaseException as exc:
            self._worker_error = str(exc) or type(exc).__name__

    def _run_parametric_analysis(self, analysis, use_gpu: bool) -> None:
        """Run/restart the checkpointed sweep and stream its console progress."""
        from strainx.core.parametric import ParametricSweep, write_sweep_source

        output = Path(self._wizard.parametric_output_directory).resolve()
        output.mkdir(parents=True, exist_ok=True)
        source = write_sweep_source(analysis, output / "_sweep_source.h5")
        stop_file = output / "STOP_AFTER_CURRENT"
        if stop_file.exists():
            stop_file.unlink()

        ranges = self._wizard.parametric_ranges

        def encode(values) -> str:
            return ":".join(str(int(value)) for value in values)

        environment = os.environ.copy()
        environment["PYTHONIOENCODING"] = "utf-8"
        if getattr(sys, "frozen", False):
            command = [sys.executable, "--parameter-sweep"]
            cwd = output
            # Let the worker finish even if the app closes during a checkpoint.
            environment["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
        else:
            cwd = Path(__file__).resolve().parents[4]
            command = [sys.executable, str(cwd / "scripts" / "run_parameter_sweep.py")]
            environment["PYTHONPATH"] = (
                str(cwd / "src") + os.pathsep + environment.get("PYTHONPATH", ""))

        command.extend([
            "--source", str(source), "--output", str(output),
            "--backend", "auto" if use_gpu else "cpu",
            "--radii", encode(ranges["subset_radius"]),
            "--spacings", encode(ranges["subset_spacing"]),
            "--strain-windows", encode(ranges["strain_window"]),
            "--temporal-spans", encode(ranges.get("temporal_span", (1, 1, 1))),
            "--stop-file", str(stop_file),
        ])
        if getattr(self._wizard, "parametric_precompute_temporal", False):
            command.append("--precompute-temporal")
        process = subprocess.Popen(
            command, cwd=str(cwd), env=environment,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._sweep_process = process
        total = (
            len(range(ranges["subset_radius"][0],
                      ranges["subset_radius"][1] + 1,
                      ranges["subset_radius"][2])) *
            len(range(ranges["subset_spacing"][0],
                      ranges["subset_spacing"][1] + 1,
                      ranges["subset_spacing"][2])))
        temporal_range = ranges.get("temporal_span", (1, 1, 1))
        precompute_phase = bool(
            getattr(self._wizard, "parametric_precompute_temporal", False)
            and any(span > 1 for span in range(
                temporal_range[0], temporal_range[1] + 1,
                temporal_range[2])))
        progress_pattern = re.compile(
            r"\[(\d+)/(\d+)\].*?(\d+(?:\.\d+)?)%")
        item_pattern = re.compile(r"\[(\d+)/(\d+)\]")
        process_fraction = 0.0
        last_case_fraction = 0.0
        assert process.stdout is not None
        for raw in process.stdout:
            line = raw.strip()
            if not line:
                continue
            match = progress_pattern.search(line)
            item = item_pattern.search(line)
            if item:
                case_fraction = 0.0
                if match:
                    case_fraction = float(match.group(3)) / 100.0
                elif "complete derived_" in line:
                    case_fraction = 1.0
                elif "complete correlation_" in line:
                    case_fraction = 0.85
                elif ("start derived_" in line or
                      "skip complete correlation" in line):
                    case_fraction = 0.85
                current = int(item.group(1))
                reported_total = max(1, int(item.group(2)))
                phase_fraction = (current - 1 + case_fraction) / reported_total
                process_fraction = (
                    0.8 + 0.2 * phase_fraction
                    if line.startswith("TEMPORAL ") else
                    0.8 * phase_fraction if precompute_phase else
                    phase_fraction)
                if getattr(analysis, "unloaded_pairs", ()):
                    process_fraction = (0.95 + 0.05 * phase_fraction
                                        if line.startswith("NOISE ") else 0.95 * process_fraction)
                last_case_fraction = case_fraction
            else:
                case_fraction = last_case_fraction
            self._progress_queue.put((process_fraction, case_fraction, line))
        code = process.wait()
        self._sweep_process = None
        completed = sorted(output.glob("correlation_r*_g*.h5"))
        if not completed:
            raise RuntimeError(
                "The sweep stopped before its first correlation checkpoint "
                "completed.")
        self._wizard.parametric_sweep = ParametricSweep.from_hdf5(completed[0])
        if code not in (0, 130):
            raise RuntimeError(f"Parameter sweep exited with code {code}.")
        self._progress_queue.put((
            1.0 if code == 0 else len(completed) / max(1, total),
            1.0 if code == 0 else 0.0,
            ("All correlation and derived-field checkpoints are complete."
             if code == 0 else
             "Stopped cleanly between sweep checkpoints.")))

    def _poll_worker(self) -> None:
        """Drain progress and complete the run, always on the GUI thread."""
        latest = None
        while True:
            try:
                latest = self._progress_queue.get_nowait()
                # Fast CUDA stages can finish between GUI polls. Keep their
                # diagnostics even when only the latest frame is repainted.
                if "CUDA" in latest[2]:
                    self._append_log(latest[2])
            except queue.Empty:
                break
        if latest is not None:
            self._on_progress(*latest)

        thread = self._thread
        if thread is None or thread.is_alive():
            return
        thread.join(0)
        self._thread = None
        self._worker_poll.stop()
        if self._worker_error is not None:
            self._on_error(self._worker_error)
        else:
            self._on_finished()

    @pyqtSlot(float, float, str)
    def _on_progress(self, process_frac: float, case_frac: float,
                     msg: str) -> None:
        self._process_pbar.setValue(
            int(max(0.0, min(1.0, process_frac)) * 1000))
        self._status_lbl.setText(self._friendly_status(msg))
        self._append_log(msg)

        import re
        m = re.search(r"\[(\d+)/(\d+)\]", msg)
        if m:
            cur_f, tot_f = int(m.group(1)), int(m.group(2))
            self._frames_lbl.findChild(QLabel, "value").setText(f"{cur_f} / {tot_f}")
            frame_idx = cur_f - 1  # 0-based
        else:
            frame_idx = self._last_shown_frame

        parametric = getattr(self._wizard, "analysis_mode", None) == "parametric"
        n_results = len(self._wizard.analysis.results)
        
        # We always want to show the LATEST frame that has a computed ROI.
        # This means while Frame 2 is tracking, we show Frame 1 (with its ROI).
        if parametric:
            # The bracket counter is a configuration number in a sweep, not
            # an image index. Keep one preview instead of decoding a new image
            # on the GUI thread for every configuration progress message.
            show_idx = 0
        elif n_results > 0:
            show_idx = n_results - 1
        else:
            show_idx = frame_idx

        # Only redraw if the frame we want to show changed, OR if a new result became available for it
        if show_idx != self._last_shown_frame or n_results != self._last_thumb_idx:
            self._last_shown_frame = show_idx
            self._last_thumb_idx = n_results
            
            if show_idx >= 0:
                self._show_frame_thumbnail(show_idx)

    @staticmethod
    def _make_progress_bar(color: str) -> QProgressBar:
        bar = QProgressBar()
        bar.setRange(0, 1000)
        bar.setValue(0)
        bar.setFixedHeight(10)
        bar.setTextVisible(False)
        bar.setStyleSheet(
            f"QProgressBar {{ background:{C_CARD}; border:0; border-radius:3px; }}"
            f"QProgressBar::chunk {{ background:{color}; border-radius:3px; }}")
        return bar

    def _toggle_log(self, visible: bool) -> None:
        self._log.setVisible(visible and not self._controls_toggle.isChecked())
        self._log_toggle.setText("Hide logs" if visible else "Show logs")

    def _append_log(self, message: str) -> None:
        """Append a distinct progress message with its wall-clock timestamp."""
        if not message or message == self._last_log_message:
            return
        self._last_log_message = message
        self._log.appendPlainText(f"[{time.strftime('%H:%M:%S')}] {message}")

    @staticmethod
    def _friendly_status(message: str) -> str:
        temporal = re.search(
            r"TEMPORAL \[(\d+)/(\d+)\]\s+([\d.]+)%\s*(.*)", message)
        if temporal:
            return (f"Temporal configuration {temporal.group(1)} of "
                    f"{temporal.group(2)}    {temporal.group(3)}%    "
                    f"{temporal.group(4)}")
        if "Initializing GPU solver" in message:
            return "Preparing solver and reference frame…"
        if "complete derived_" in message:
            return "Strain caches saved for this radius and grid."
        if "complete correlation_" in message:
            return "Correlation data saved; preparing strain caches…"
        if "skip complete correlation" in message:
            return "Correlation checkpoint already exists; checking strain caches…"
        if "start derived_" in message:
            return "Building strain caches for this radius and grid…"
        if "start correlation_" in message:
            return "Starting correlation for this radius and grid…"
        match = re.search(
            r"\[(\d+)/(\d+)\]\s*r=(\d+)\s+g=(\d+)\s+"
            r"([\d.]+)%\s*(.*)", message)
        if match:
            return (f"Case {match.group(1)} of {match.group(2)}    "
                    f"radius {match.group(3)} px    grid {match.group(4)} px    "
                    f"{match.group(5)}%    {match.group(6).strip()}")
        return message

    def _show_frame_thumbnail(self, idx: int) -> None:
        """Draw the deformed-image thumbnail with a cyan ROI overlay."""
        import cv2
        import os

        analysis = self._wizard.analysis
        paths = analysis.def_paths

        if idx < 0 or idx >= len(paths):
            return

        try:
            img = cv2.imread(paths[idx], cv2.IMREAD_GRAYSCALE)
            if img is None:
                return
            H, W = img.shape

            # --- compute thumbnail dimensions ---
            thumb_w = min(W, self._preview_lbl.width() - 20)
            thumb_h = int(thumb_w * H / W)
            if thumb_h > self._preview_lbl.height() - 20:
                thumb_h = self._preview_lbl.height() - 20
                thumb_w = int(thumb_h * W / H)
            thumb_w = max(1, thumb_w)
            thumb_h = max(1, thumb_h)

            img_small = cv2.resize(img, (thumb_w, thumb_h))
            rgb = cv2.cvtColor(img_small, cv2.COLOR_GRAY2RGB)

            # --- Draw live ROI overlay ---
            try:
                dense_mask = self._thumbnail_source_mask(idx)
                if dense_mask is not None and dense_mask.any():
                    thumb_mask = cv2.resize(
                        dense_mask.astype(np.uint8, copy=False), (thumb_w, thumb_h),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    roi_pixels = thumb_mask > 0
                    if roi_pixels.any():
                        cyan = np.array([109, 189, 201], dtype=np.float32)
                        rgb[roi_pixels] = (
                            rgb[roi_pixels].astype(np.float32) * 0.55
                            + cyan * 0.45
                        ).astype(np.uint8)
            except Exception:
                import traceback
                traceback.print_exc()

            # --- Push to screen ---
            h, w = rgb.shape[:2]
            self._current_thumb_array = np.ascontiguousarray(rgb)
            qimg = QImage(
                self._current_thumb_array.data, w, h, w * 3,
                QImage.Format.Format_RGB888,
            )
            self._preview_lbl.show_frame(QPixmap.fromImage(qimg))
        except Exception:
            import traceback
            traceback.print_exc()

    def _thumbnail_source_mask(self, idx: int) -> Optional[np.ndarray]:
        """Show material on the displayed deformed image, independent of fit success."""
        analysis = self._wizard.analysis
        frame = idx + 1  # def_paths excludes the reference
        static = analysis.roi_mask
        if analysis.approved_masks is not None:
            return static & analysis.approved_masks.mask(frame)
        if analysis.params.dynamic_roi in ("None", None):
            return static
        for index, material in getattr(analysis, "_live_preview_masks", ()):
            if index == frame:
                return static & material
        # A live frame has no known material mask until its detector runs.
        return None

    @pyqtSlot()
    def _on_finished(self) -> None:
        self._timer.stop()
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.setVisible(False)
        sync_stepper = getattr(self._wizard, "sync_stepper", None)
        if callable(sync_stepper):
            sync_stepper()
        if self._stop_requested:
            self._controls_toggle.setChecked(False)
            self._status_lbl.setStyleSheet(WARNING_STYLE)
            self._status_lbl.setText(
                "Analysis cancelled. You can go back to adjust parameters or retry.")
            self._back_btn.setVisible(True)
            self._retry_btn.setVisible(True)
            return
        self._process_pbar.setValue(1000)
        if getattr(self._wizard, "analysis_mode", None) == "parametric":
            sweep = self._wizard.parametric_sweep
            n = len(sweep.cases) if sweep is not None else 0
            self._status_lbl.setText(
                f"Parameter sweep ready - {n} correlation checkpoint"
                f"{'s' if n != 1 else ''} available.")
            self._status_lbl.setStyleSheet(
                f"color:{C_SUCCESS}; font-size:13px; font-weight:600;")
            self._wizard.go_parametric_results()
            return
        n = len(self._wizard.analysis.results)
        self._status_lbl.setText(
            f"Analysis complete - {n} frame{'s' if n != 1 else ''} processed."
        )
        self._status_lbl.setStyleSheet(f"color:{C_SUCCESS}; font-size:13px; font-weight:600;")
        # This method is called only by the GUI-owned poll timer after the
        # native worker has stopped; navigation is therefore safe and immediate.
        self._wizard.go_results()

    @pyqtSlot(str)
    def _on_error(self, msg: str) -> None:
        self._timer.stop()
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.setVisible(False)
        self._back_btn.setVisible(True)
        self._retry_btn.setVisible(True)
        self._controls_toggle.setChecked(False)
        self._log_toggle.setChecked(True)
        sync_stepper = getattr(self._wizard, "sync_stepper", None)
        if callable(sync_stepper):
            sync_stepper()
        self._status_lbl.setText(f"Error: {msg}")
        self._status_lbl.setStyleSheet(WARNING_STYLE)
        from PyQt6.QtWidgets import QMessageBox
        QMessageBox.critical(self, "Analysis failed", msg)

    def _cancel(self) -> None:
        self._stop_requested = True
        if getattr(self._wizard, "analysis_mode", None) == "parametric":
            output = getattr(self._wizard, "parametric_output_directory", "")
            if output:
                Path(output, "STOP_AFTER_CURRENT").write_text(
                    "Stop after the active radius/spacing correlation.\n",
                    encoding="utf-8")
            self._cancel_btn.setEnabled(False)
            self._status_lbl.setText(
                "Stop requested — finishing the current correlation checkpoint…")
            return
        self._wizard.analysis.cancel()
        self._cancel_btn.setEnabled(False)
        self._status_lbl.setText("Cancelling…")

    def shutdown(self, timeout_ms: int = 5000) -> bool:
        """Cancel and join the worker before the Qt widget tree is destroyed."""
        thread = self._thread
        if thread is None or not thread.is_alive():
            self._worker_poll.stop()
            return True
        if getattr(self._wizard, "analysis_mode", None) == "parametric":
            output = getattr(self._wizard, "parametric_output_directory", "")
            if output:
                Path(output, "STOP_AFTER_CURRENT").write_text(
                    "Stop after the active radius/spacing correlation.\n",
                    encoding="utf-8")
        else:
            self._wizard.analysis.cancel()
        thread.join(max(0, int(timeout_ms)) / 1000.0)
        stopped = not thread.is_alive()
        if stopped:
            self._worker_poll.stop()
        return stopped

    def _tick_elapsed(self) -> None:
        s = int(time.perf_counter() - self._t_start)
        progress = self._process_pbar.value() / self._process_pbar.maximum()
        remaining = round(s * (1 - progress) / progress) if progress > 0 else 0
        self._eta.findChild(QLabel, "value").setText(
            f"{remaining // 60}:{remaining % 60:02d}" if progress >= .01 and s else "—")
        self._elapsed_lbl.findChild(QLabel, "value").setText(
            f"{s // 60}:{s % 60:02d}"
        )


# ---------------------------------------------------------------------------
# Tiny stat display widget
# ---------------------------------------------------------------------------

def _stat_label(title: str, value: str) -> QWidget:
    w = QWidget()
    w.setObjectName("analysisStatCard")
    w.setFixedSize(150, 74)
    w.setStyleSheet(
        f"QWidget#analysisStatCard{{background:{C_CARD};"
        f"border:1px solid {C_BORDER};border-radius:3px;"
        "}"
    )
    lay = QVBoxLayout(w)
    lay.setContentsMargins(14, 8, 14, 8)
    lay.setSpacing(2)

    t = QLabel(title.upper())
    t.setObjectName("title")
    t.setStyleSheet(
        f"color:{C_TEXT2}; font-size:9px; font-weight:700; "
        f"letter-spacing:0.8px; background:transparent; border:none;"
    )
    t.setAlignment(Qt.AlignmentFlag.AlignCenter)
    lay.addWidget(t)

    v = QLabel(value)
    v.setObjectName("value")
    v.setStyleSheet(
        f"color:{C_TEXT}; font-size:20px; font-weight:700; "
        f"font-family:'Fira Code','JetBrains Mono',monospace; "
        f"background:transparent; border:none;"
    )
    v.setAlignment(Qt.AlignmentFlag.AlignCenter)
    lay.addWidget(v)

    return w
