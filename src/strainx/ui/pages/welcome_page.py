"""
welcome_page.py — Step 1: Import video or images
"""
from __future__ import annotations
import os
import json
import re
from typing import TYPE_CHECKING, Optional
import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal, pyqtSlot, QObject, QThread
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QFileDialog, QFrame, QSizePolicy,
    QMessageBox, QProgressDialog, QStyle,
)

from strainx.core.units import Calibration

if TYPE_CHECKING:
    from strainx.ui.wizard import Wizard
from strainx.ui.components import FooterButton
from strainx.ui.image_importer import ImageSequenceImporterDialog

from strainx.ui.theme import (
    C_ACCENT, C_BG, C_BORDER, C_CARD, C_SUCCESS,
    C_SURFACE, C_TEXT, C_TEXT2,
)


# When an export folder contains two encodings of the same numbered frame
# (for example frame_000001.png and frame_000001.tiff), treating both files as
# successive images creates a zero-motion pair between every real pair. Prefer
# the highest-fidelity encoding and keep exactly one path per basename stem.
_IMAGE_EXTENSION_PRIORITY = {
    ".tiff": 0, ".tif": 1, ".png": 2,
    ".bmp": 3, ".jpg": 4, ".jpeg": 5,
}


def _deduplicate_image_paths(paths: list[str]) -> tuple[list[str], int]:
    """Return one deterministic image per case-insensitive basename stem."""
    selected: dict[str, str] = {}
    for path in paths:
        stem, ext = os.path.splitext(os.path.basename(path))
        key = stem.casefold()
        incumbent = selected.get(key)
        if incumbent is None:
            selected[key] = path
            continue
        incumbent_ext = os.path.splitext(incumbent)[1].lower()
        candidate_rank = _IMAGE_EXTENSION_PRIORITY.get(ext.lower(), 99)
        incumbent_rank = _IMAGE_EXTENSION_PRIORITY.get(incumbent_ext, 99)
        if (candidate_rank, path.casefold()) < (incumbent_rank,
                                               incumbent.casefold()):
            selected[key] = path
    unique = sorted(selected.values(), key=str.casefold)
    return unique, len(paths) - len(unique)


# color shortcuts


class _HDF5LoadWorker(QObject):
    """Load a complete session without blocking Qt's GUI thread."""

    progress = pyqtSignal(int, str)
    loaded = pyqtSignal(object, str)
    failed = pyqtSignal(str)

    def __init__(self, path: str) -> None:
        super().__init__()
        self.path = path

    @pyqtSlot()
    def run(self) -> None:
        try:
            import h5py
            with h5py.File(self.path, "r") as handle:
                is_parametric = any(name in handle.attrs for name in (
                    "sweep_cache_schema", "derived_cache_schema",
                    "temporal_cache_schema")) or (
                    os.path.basename(self.path) == "_sweep_source.h5" and
                    os.path.isfile(os.path.join(
                        os.path.dirname(self.path), "manifest.json")))
            if is_parametric:
                from strainx.core.parametric import ParametricSweep
                self.progress.emit(15, "Reading parametric sweep manifest…")
                sweep = ParametricSweep.from_hdf5(self.path)
                self.progress.emit(100, "Parametric sweep ready")
                self.loaded.emit(sweep, self.path)
                return
            from strainx.core.analysis import DICAnalysis
            analysis = DICAnalysis()
            analysis.load_hdf5(
                self.path,
                progress_cb=lambda frac, message: self.progress.emit(
                    int(round(frac * 100.0)), message))
            self.loaded.emit(analysis, self.path)
        except Exception as exc:
            self.failed.emit(str(exc))


ImageLoadSettingsDialog = ImageSequenceImporterDialog


class WelcomePage(QWidget):
    ready = pyqtSignal()

    def __init__(self, wizard: "Wizard") -> None:
        super().__init__()
        self._wizard = wizard
        self._hdf5_thread: Optional[QThread] = None
        self._hdf5_worker: Optional[_HDF5LoadWorker] = None
        self._hdf5_progress: Optional[QProgressDialog] = None
        self._build_ui()

    def _get_safe_start_dir(self, attr_name: str) -> str:
        """Guarantees the file dialog never defaults to the project 'src' root."""
        d = getattr(self._wizard.analysis, attr_name, "")
        if not d or not os.path.isdir(d):
            d = os.path.expanduser("~")
        return d

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.setObjectName("welcomePage")
        self.setStyleSheet(f"QWidget#welcomePage{{background:{C_BG};}}")
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        rail = QWidget()
        rail.setFixedWidth(318)
        rail.setObjectName("sourceRail")
        rail.setStyleSheet(f"#sourceRail{{background:{C_SURFACE};border-right:1px solid {C_BORDER};}}")
        form = QVBoxLayout(rail)
        form.setContentsMargins(20, 24, 20, 16)
        form.setSpacing(8)
        self._mode_badge = QLabel()
        self._mode_badge.setStyleSheet(f"color:{C_TEXT};font-size:16px;font-weight:600;background:transparent")
        form.addWidget(self._mode_badge)
        form.addSpacing(14)
        for title, callback in (("Open video…", self._import_video),
                                ("Open image sequence…", self._load_images)):
            action = QPushButton(title)
            action.setFixedHeight(33)
            action.clicked.connect(callback)
            form.addWidget(action)
        form.addSpacing(18)
        self._status_box = QFrame()
        info = QVBoxLayout(self._status_box)
        info.setContentsMargins(0, 0, 0, 0)
        info.setSpacing(4)
        for title, attr in (("Reference", "_status_ref"), ("Deformed frames", "_status_def"),
                            ("Frame rate", "_status_fps"), ("Scale", "_scale")):
            caption = QLabel(title)
            caption.setStyleSheet(f"background:transparent;color:{C_TEXT2};font-size:11px")
            info.addWidget(caption)
            value = QLabel()
            value.setWordWrap(True)
            value.setTextFormat(Qt.TextFormat.PlainText)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            value.setStyleSheet(f"background:transparent;color:{C_TEXT};font-size:13px;padding-bottom:10px")
            setattr(self, attr, value)
            info.addWidget(value)
        self._status_box.hide()
        form.addWidget(self._status_box)
        form.addStretch()
        resume = QPushButton("Open HDF5…")
        resume.clicked.connect(self._load_hdf5)
        form.addWidget(resume)
        body.addWidget(rail)
        self._preview = QLabel("No image selected")
        self._preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._preview.setStyleSheet(f"color:{C_TEXT2};background:{C_BG};font-size:13px")
        self._reference = None
        body.addWidget(self._preview, 1)
        root.addLayout(body, 1)

        footer = QWidget()
        footer.setObjectName("welcomeFooter")
        footer.setStyleSheet(
            f"QWidget#welcomeFooter{{background:{C_SURFACE};"
            f"border-top:1px solid {C_BORDER};}}")
        footer_lay = QHBoxLayout(footer)
        footer_lay.setContentsMargins(20, 10, 20, 10)
        modes = QPushButton("Analysis modes")
        go_modes = getattr(self._wizard, "go_modes", None)
        if callable(go_modes):
            modes.clicked.connect(go_modes)
        else:
            modes.setVisible(False)
        footer_lay.addWidget(modes)
        footer_lay.addStretch()

        self._next_btn = FooterButton("Continue to ROI")
        self._next_btn.setProperty("class", "accent")
        self._next_btn.setFixedHeight(38)
        self._next_btn.setMinimumWidth(160)
        self._next_btn.setEnabled(False)
        self._next_btn.clicked.connect(self._wizard.go_roi)
        footer_lay.addWidget(self._next_btn)

        root.addWidget(footer)

    def _import_video(self) -> None:
        from strainx.ui.video_importer import VideoImporterDialog

        start_dir = self._get_safe_start_dir("last_video_directory")
        dlg = VideoImporterDialog(
            self, start_dir=start_dir,
            initial_calibration=self._wizard.analysis.calibration)

        if dlg.exec() == 0 or not dlg.extracted_paths:
            return

        # CRITICAL FIX: Save the source video folder, not the extracted frames folder!
        if hasattr(dlg, 'video_path') and dlg.video_path:
            self._wizard.analysis.last_video_directory = os.path.dirname(dlg.video_path)
            self._wizard.analysis.save_settings()

        paths = dlg.extracted_paths
        ref_idx = dlg.reference_index
        ref_path = paths[ref_idx]

        # Immediate-frame DIC requires a chronological chain beginning at the
        # selected reference. Frames before it cannot be inserted ahead of it,
        # and joining the frame before and after it after removing only the
        # reference creates a false, non-adjacent interval.
        def_paths = paths[ref_idx + 1:]
        if not def_paths:
            QMessageBox.warning(
                self, "Reference has no following frames",
                "Choose a reference frame earlier in the sequence. "
                "Analysis proceeds forward from it.")
            return
        analysis = self._wizard.analysis
        analysis.calibration = dlg.get_calibration()
        analysis.save_settings()

        original_fps = 1.0
        out_dir = os.path.dirname(paths[0])
        meta_path = os.path.join(out_dir, "dic_metadata.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                    if "fps" in meta:
                        original_fps = float(meta["fps"])
            except Exception:
                pass

        analysis.fps = original_fps

        analysis.set_reference(ref_path)
        analysis.clear_deformed()
        self._wizard.seed_xy = None
        for p in def_paths:
            analysis.add_deformed(p)

        self._update_status(ref_path, def_paths, analysis.fps)

    def _load_images(self) -> None:
        start_dir = self._get_safe_start_dir("last_image_directory")
        folder = QFileDialog.getExistingDirectory(self, "Select Image Folder", start_dir)
        if not folder:
            return

        self._wizard.analysis.last_image_directory = folder
        self._wizard.analysis.save_settings()

        valid_exts = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp"}
        img_files = []
        roi_auto_path = None  # Track an auto-detected ROI

        try:
            for f in os.listdir(folder):
                ext = os.path.splitext(f)[1].lower()
                full_path = os.path.join(folder, f)

                # Match 'roi' as a standalone token so frames like 'android_01.png'
                # or 'centroid_02.png' are not mistaken for an ROI mask.
                stem = os.path.splitext(f)[0].lower()
                if (ext in valid_exts and
                        re.search(r"(?:^|[^a-z0-9])roi(?:$|[^a-z0-9])", stem)):
                    roi_auto_path = full_path
                elif ext in valid_exts:
                    img_files.append(full_path)
        except Exception as e:
            QMessageBox.critical(self, "Could not read folder", f"Could not read folder:\n{e}")
            return

        img_files, duplicate_count = _deduplicate_image_paths(img_files)

        if len(img_files) < 2:
            QMessageBox.warning(self, "Not enough images", "The folder must contain at least 2 images.")
            return

        if duplicate_count:
            QMessageBox.information(
                self, "Duplicate frame encodings ignored",
                f"Ignored {duplicate_count} image file(s) whose frame name "
                "was already present in another format. One image per frame "
                "will be analysed.")

        # Attempt to read metadata
        original_fps = None
        metadata_calibration = None
        meta_path = os.path.join(folder, "dic_metadata.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                    if "fps" in meta:
                        original_fps = float(meta["fps"])
                    if "calibration" in meta:
                        metadata_calibration = Calibration.from_dict(meta["calibration"])
            except Exception:
                pass

        try:
            # We pass the auto-detected path to the dialog so it's pre-filled
            dlg = ImageLoadSettingsDialog(
                img_files, folder, original_fps,
                initial_calibration=(metadata_calibration or
                                     self._wizard.analysis.calibration),
                parent=self)
            if roi_auto_path:
                dlg.roi_edit.setText(roi_auto_path)

            if dlg.exec() == 0:
                return
            _step, _limit, roi_path, _source_fps = dlg.get_settings()
            selected_paths = dlg.selected_paths()
            effective_fps = dlg.effective_fps()
            self._wizard.analysis.calibration = dlg.get_calibration()
            # Persist immediately. Setting it here and relying on some later
            # save meant a pixel size entered at import was lost if the session
            # ended before anything else happened to write the settings.
            self._wizard.analysis.save_settings()
        except Exception as e:
            QMessageBox.critical(self, "Could not open settings", f"Failed to open settings dialog:\n{e}")
            return

        if len(selected_paths) < 2:
            QMessageBox.warning(
                self, "Invalid selection",
                "The selection must contain one reference image and at least "
                "one deformed image.")
            return

        # The importer returns exactly what its scrubber and playback preview
        # showed: the first path is the chosen reference, followed by sampled
        # deformed frames. No second sampling pipeline is applied here.
        ref = selected_paths[0]
        defs = selected_paths[1:]

        analysis = self._wizard.analysis
        analysis.fps = effective_fps

        analysis.set_reference(ref)
        analysis.clear_deformed()
        self._wizard.seed_xy = None
        for p in defs:
            analysis.add_deformed(p)

        if roi_path:
            try:
                analysis.set_roi_from_file(roi_path)
            except Exception as e:
                QMessageBox.warning(self, "Could not load ROI", f"Could not load selected ROI mask:\n{e}")

        self._update_status(ref, defs, analysis.fps)

    def _load_hdf5(self) -> None:
        if self._hdf5_thread is not None and self._hdf5_thread.isRunning():
            return
        start_dir = self._get_safe_start_dir("last_hdf5_directory")
        path, _ = QFileDialog.getOpenFileName(self, "Load HDF5 Session", start_dir, "HDF5 Files (*.h5 *.hdf5)")
        if not path:
            return

        progress = QProgressDialog(
            f"Opening {os.path.basename(path)}…", "", 0, 100, self)
        progress.setWindowTitle("Loading HDF5 session")
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setCancelButton(None)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        progress.setMinimumWidth(430)
        progress.show()

        thread = QThread(self)
        worker = _HDF5LoadWorker(path)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_hdf5_progress)
        worker.loaded.connect(self._on_hdf5_loaded)
        worker.failed.connect(self._on_hdf5_failed)
        worker.loaded.connect(thread.quit)
        worker.failed.connect(thread.quit)
        worker.loaded.connect(worker.deleteLater)
        worker.failed.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._clear_hdf5_loader)

        self._hdf5_progress = progress
        self._hdf5_thread = thread
        self._hdf5_worker = worker
        thread.start()

    def open_hdf5(self) -> None:
        """Public entry used by the workflow selection screen."""
        self._load_hdf5()

    def _on_hdf5_progress(self, value: int, message: str) -> None:
        if self._hdf5_progress is not None:
            self._hdf5_progress.setLabelText(message)
            self._hdf5_progress.setValue(max(0, min(100, int(value))))

    def _close_hdf5_progress(self) -> None:
        if self._hdf5_progress is not None:
            self._hdf5_progress.setValue(100)
            self._hdf5_progress.close()
            self._hdf5_progress.deleteLater()
            self._hdf5_progress = None

    def _on_hdf5_loaded(self, analysis, path: str) -> None:
        self._close_hdf5_progress()
        from strainx.core.parametric import ParametricSweep
        if isinstance(analysis, ParametricSweep):
            self._wizard.parametric_sweep = analysis
            self._wizard.analysis_mode = "parametric"
            # The manifest itself is parsed by the loader thread. Defer the
            # first frame/cache read as well so entering the viewer cannot
            # freeze the main window for a large sweep.
            self._wizard.go_parametric_results(defer_initial_load=True)
            return
        analysis.last_hdf5_directory = os.path.dirname(path)
        try:
            analysis.save_settings()
        except Exception:
            pass

        # Swap only after the new session is complete. If loading fails, the
        # currently open analysis remains untouched and usable.
        self._wizard.analysis = analysis
        self._wizard.seed_xy = None
        self._wizard.use_gpu = bool(getattr(analysis, "prefer_gpu", True))
        self._wizard.go_results()

    def _on_hdf5_failed(self, message: str) -> None:
        self._close_hdf5_progress()
        QMessageBox.critical(
            self, "Could not load session", f"Failed to load session:\n{message}")

    def _clear_hdf5_loader(self) -> None:
        self._hdf5_worker = None
        self._hdf5_thread = None

    def on_enter(self) -> None:
        mode = getattr(self._wizard, "analysis_mode", None)
        if mode == "parametric":
            self._mode_badge.setText("Parameter sweep")
            self._mode_badge.setVisible(True)
        elif mode == "single":
            self._mode_badge.setText("Single analysis")
            self._mode_badge.setVisible(True)
        else:
            self._mode_badge.setVisible(False)
        analysis = self._wizard.analysis
        if analysis.ref_path and analysis.def_paths:
            self._update_status(analysis.ref_path, analysis.def_paths, analysis.fps)
        else:
            self._reference = None
            self._fit_reference()
            self._status_box.setVisible(False)
            self._next_btn.setEnabled(False)

    def reset_page(self) -> None:
        """Clear imported-dataset visuals when a new session begins."""
        self._reference = None
        self._preview.setText("No image selected")
        self._status_ref.setText("")
        self._status_def.setText("")
        self._status_fps.setText("")
        self._status_box.setVisible(False)
        self._next_btn.setEnabled(False)
        self._mode_badge.setVisible(False)

    def shutdown(self) -> None:
        thread = self._hdf5_thread
        if thread is not None and thread.isRunning():
            thread.quit()
            thread.wait(2000)

    def _update_status(self, ref: str, defs: list, fps: float) -> None:
        from PyQt6.QtGui import QImage, QPixmap
        self._status_ref.setText(os.path.basename(ref))
        self._status_ref.setToolTip(ref)
        self._status_def.setText(f"{len(defs):,}")
        self._status_fps.setText(f"{fps:g} fps    {1000/fps:.3g} ms" if fps > 0 else "Unspecified")
        self._scale.setText(self._wizard.analysis.calibration.describe())
        self._status_box.show()
        self._next_btn.setEnabled(bool(defs))
        image = getattr(self._wizard.analysis, "_ref_image", None)
        self._reference = None
        if image is not None and image.ndim == 2:
            pixels = np.ascontiguousarray(np.clip(image * 255, 0, 255), dtype=np.uint8)
            h, w = pixels.shape
            self._reference = QPixmap.fromImage(QImage(
                pixels.data, w, h, pixels.strides[0], QImage.Format.Format_Grayscale8))
        self._fit_reference()

    def _fit_reference(self):
        if self._reference is None:
            self._preview.setText("No image selected")
        else:
            self._preview.setPixmap(self._reference.scaled(
                self._preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "_reference"):
            self._fit_reference()
