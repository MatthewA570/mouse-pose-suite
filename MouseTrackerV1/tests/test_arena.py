import csv
import json
import queue
import threading
from types import SimpleNamespace
import cv2
import numpy as np
import pytest
from mouse_pose_suite.common.arena import Calibration, Measurements, detect, validate_video


def calibration():
    return Calibration(dict(version=1, image_size=[200,150], corners=[[20,20],[180,20],[180,130],[20,130]], width_cm=40, height_cm=30, border_cm=5))


def test_mapping_scaling_and_validation():
    cal = calibration()
    np.testing.assert_allclose(cal.map([100,75]), [20,15], atol=1e-5)
    np.testing.assert_allclose(cal.scaled([400,300]).map([200,150]), [20,15], atol=1e-5)
    with pytest.raises(ValueError): cal.scaled([400,200])
    with pytest.raises(ValueError): Calibration(dict(cal.data, border_cm=16))
    with pytest.raises(ValueError): Calibration(dict(cal.data, corners=[[20,20],[180,130],[180,20],[20,130]]))
    with pytest.raises(ValueError): Calibration(dict(cal.data, image_size=[200,150,1]))
    restored = Calibration(json.loads(json.dumps(cal.data)))
    np.testing.assert_allclose(restored.matrix, cal.matrix)


@pytest.mark.parametrize('corners', [
    [[20,20],[180,20],[180,130],[20,130]],
    [[35,20],[165,30],[185,130],[10,120]],
])
def test_physical_grid(corners):
    cal = Calibration(dict(calibration().data, corners=corners))
    lines = cal.grid_segments(5)
    assert lines.shape == (16, 2, 2)
    physical = cv2.perspectiveTransform(lines.reshape(-1,1,2), cal.matrix).reshape(-1,2,2)
    np.testing.assert_allclose(physical[:9,:,0], np.repeat(np.arange(0,41,5)[:,None],2,axis=1), atol=1e-4)
    np.testing.assert_allclose(physical[:9,:,1], np.tile([0,30],(9,1)), atol=1e-4)
    np.testing.assert_allclose(physical[9:,:,1], np.repeat(np.arange(0,31,5)[:,None],2,axis=1), atol=1e-4)
    np.testing.assert_allclose(physical[9:,:,0], np.tile([0,40],(7,1)), atol=1e-4)
    np.testing.assert_allclose(cal.scaled([400,300]).grid_segments(5), lines*2, atol=1e-4)
    partial = cv2.perspectiveTransform(cal.grid_segments(7).reshape(-1,1,2), cal.matrix).reshape(-1,2,2)
    np.testing.assert_allclose(partial[:7,0,0], [0,7,14,21,28,35,40], atol=1e-4)
    np.testing.assert_allclose(partial[7:,0,1], [0,7,14,21,28,30], atol=1e-4)
    assert cal.grid_segments(100).shape == (4,2,2)
    for spacing in (0, -1, float('nan'), float('inf'), 1e-300, .07):
        with pytest.raises(ValueError): cal.grid_segments(spacing)


def test_tracker_grid_display_and_source_changes(tmp_path, monkeypatch):
    from PyQt5.QtGui import QColor
    from PyQt5.QtWidgets import QApplication, QFileDialog, QLabel, QPushButton

    from mouse_pose_suite.common import arena_dialog
    from mouse_pose_suite.tools.tracker.view import TrackerView
    app = QApplication.instance() or QApplication([])
    video = tmp_path/'grid.avi'
    writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(200,150))
    for _ in range(3): writer.write(np.zeros((150,200,3),np.uint8))
    writer.release()
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(video), ''))
    monkeypatch.setattr(arena_dialog, 'ArenaDialog', lambda *args, **kwargs: SimpleNamespace(
        calibration=dict(calibration().data, crop_padding=10), exec_=lambda: 1))
    view = TrackerView(SimpleNamespace(log_line=lambda *args: None))
    def assert_grid_at(x, y):
        image = view.preview.grab().toImage()
        x,y = view.preview.img_to_view(x,y)
        # Antialiasing distributes a thin line across neighboring pixels.
        colors = [QColor(image.pixel(round(x)+dx,round(y)+dy))
                  for dx in (-1,0,1) for dy in (-1,0,1)]
        assert any(c.red() > 180 and c.blue() > 180 and c.green() < 160 for c in colors)
    try:
        assert not view.show_arena_grid.isEnabled()
        view.open_video()
        view.setup_arena()
        assert view.active_arena_crop().padding_percent == 10
        assert view.show_arena_grid.isChecked()
        assert view.grid_spacing.value() == 5
        original = view.preview.arena_grid_segments.copy()
        frame = view.preview.frame_bgr.copy()
        view.preview.set_edit_enabled(False)
        view.preview.set_show_zones(False)
        assert_grid_at(60,60)
        # Canvas-only painting leaves the frames consumed by inference/export intact.
        np.testing.assert_array_equal(view.preview.frame_bgr, frame)
        view.preview.crop = [40,30,160,120]
        view.apply_roi()
        assert view.active_arena_crop() is None
        assert view.preview.arena_grid_offset == (40,30)
        assert view.preview.frame_bgr.shape[:2] == (90,120)
        np.testing.assert_array_equal(view.preview.arena_grid_segments, original)
        assert_grid_at(60-40,60-30)
        view.preview.resize(1100,700)
        assert_grid_at(60-40,60-30)
        view.reset_full_roi()
        assert view.active_arena_crop() is not None
        assert view.preview.arena_grid_offset == (0,0)
        view.show_arena_grid.setChecked(False)
        assert not len(view.preview.arena_grid_segments)
        view.show_arena_grid.setChecked(True)
        view.grid_spacing.setValue(.01)
        assert not len(view.preview.arena_grid_segments)
        assert 'Increase cell size' in view.grid_status.text()
        view.grid_spacing.setValue(7)
        assert len(view.preview.arena_grid_segments) == 13
        view.configure_crop(True)
        crop = view.active_arena_crop()
        assert crop is not None and view.crop_preview.pixmap() is not None
        monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: ('', ''))
        view.open_video()
        assert view.grid_calibration is not None
        assert view.active_arena_crop() is crop

        other_video = tmp_path / 'other.avi'
        writer = cv2.VideoWriter(str(other_video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (400, 300))
        writer.write(np.zeros((300, 400, 3), np.uint8))
        writer.release()
        monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(other_video), ''))
        refresh = view.refresh_current_frame_display

        def refresh_new_source():
            assert view.active_arena_crop() is None
            assert view.crop_data is None
            refresh()

        with monkeypatch.context() as patch:
            patch.setattr(view, 'refresh_current_frame_display', refresh_new_source)
            view.open_video()
        assert (view.frame_w, view.frame_h) == (400, 300)
        assert not view.auto_crop.isChecked()
        assert view.crop_preview.isHidden() and view.crop_preview.pixmap() is None
        assert view.grid_calibration is None and view.arena_calibration is None
        assert not view.show_arena_grid.isEnabled()
        assert not len(view.preview.arena_grid_segments)
        view.setup_arena()
        webcam_buttons = [b for b in view.findChildren(QPushButton) if b.text() == 'Use Webcam']
        assert len(webcam_buttons) == 1
        assert not webcam_buttons[0].isEnabled()
        assert any(
            lbl.text() == 'Not functional' and lbl.objectName() == 'subtext'
            for lbl in view.findChildren(QLabel)
        )
        webcam_buttons[0].click()
        assert view.source_mode == 'video'

        from mouse_pose_suite.tools.tracker.legacy import MainWindow as LegacyMainWindow
        legacy_box = LegacyMainWindow.build_file_box(view)
        legacy_buttons = [b for b in legacy_box.findChildren(QPushButton) if b.text() == 'Use Webcam']
        assert len(legacy_buttons) == 1
        assert not legacy_buttons[0].isEnabled()
        assert any(
            lbl.text() == 'Not functional' and lbl.objectName() == 'subtext'
            for lbl in legacy_box.findChildren(QLabel)
        )
        legacy_box.deleteLater()

        webcam = cv2.VideoCapture(str(video))
        monkeypatch.setattr(cv2, 'VideoCapture', lambda _: webcam)
        view.open_webcam()
        assert view.source_mode == 'webcam'
        assert view.grid_calibration is None and not len(view.preview.arena_grid_segments)
        assert view.crop_data is None and not view.auto_crop.isChecked()
    finally:
        view.cleanup()
        view.close()


def test_time_distance_gaps_and_boundaries():
    cal = calibration()
    state = Measurements(cal, 10)
    assert state.update([100,75])[-1] == 'Center'
    row = state.update([140,75])
    assert row[2] == pytest.approx(25)
    assert row[3] == pytest.approx(2.5)
    state.update(None)
    state.update([21,75])
    state.update([-1,75])
    summary = state.summary()
    assert summary['analyzed_sec'] == pytest.approx(.5)
    assert summary['center_sec'] == pytest.approx(.2)
    assert summary['periphery_sec'] == pytest.approx(.1)
    assert summary['missing_sec'] == pytest.approx(.2)
    assert summary['distance_cm'] == pytest.approx(2.5)
    assert summary['transitions'] == 0
    inv = np.linalg.inv(cal.matrix)
    p = cv2.perspectiveTransform(np.float32([[[5,5]]]), inv)[0,0]
    assert Measurements(cal,10).update(p)[-1] == 'Center'


def test_perspective():
    cal = Calibration(dict(calibration().data, corners=[[35,20],[165,30],[185,130],[10,120]]))
    points = cv2.perspectiveTransform(np.float32([[[20,15],[30,15]]]), np.linalg.inv(cal.matrix))[0]
    state = Measurements(cal, 10)
    state.update(points[0])
    assert state.update(points[1])[3] == pytest.approx(2.5, abs=1e-5)


def test_dark_floor_and_ambiguity():
    frame = np.full((300,400,3), 220, np.uint8)
    polygon = np.int32([[70,40],[330,60],[350,260],[50,250]])
    cv2.fillConvexPoly(frame, polygon, (20,20,20))
    cv2.circle(frame,(150,150),15,(255,255,255),-1)
    np.testing.assert_allclose(detect(frame), polygon, atol=4)
    with pytest.raises(ValueError): detect(np.zeros_like(frame))
    frame[:] = 220
    cv2.rectangle(frame,(20,50),(170,250),(10,10,10),-1)
    cv2.rectangle(frame,(220,50),(370,250),(10,10,10),-1)
    with pytest.raises(ValueError): detect(frame)


class Tensor:
    def __init__(self, value): self.value = np.array(value, dtype=np.float32)
    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self.value
    def __len__(self): return len(self.value)


def result(point):
    return SimpleNamespace(keypoints=SimpleNamespace(xy=Tensor([[point]*7]), conf=Tensor([[1]*7])), boxes=SimpleNamespace(conf=Tensor([.9])))


def test_worker_exports_and_resets(tmp_path):
    from multi_gpu_worker import _process_video
    video = tmp_path/'input.avi'
    writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(200,150))
    for _ in range(6): writer.write(np.zeros((150,200,3),np.uint8))
    writer.release()
    sizes = []
    class Model:
        def predict(self, frames, **kwargs):
            sizes.append(kwargs['imgsz'])
            return [result([100,75]) for _ in frames]
    task = dict(video=str(video), output_dir=str(tmp_path), model_path='fake', export_json=False, export_csv=True, export_annotated=True, export_raw=True, arena_calibration=calibration().data, imgsz=1280)
    for _ in range(2):
        output = _process_video(Model(),None,dict(device='cpu',name='CPU',kind='cpu'),task,queue.Queue(),0,threading.Event(),dict(batch=2,max_batch=2))
        assert output['arena_summary']['center_sec'] == pytest.approx(.6)
        assert output['arena_summary']['distance_cm'] == 0
    with (tmp_path/'input_CSV.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    assert rows[0]['zone'] == 'Center'
    assert rows[0]['zone_layout'] and not rows[1]['zone_layout']
    assert len(json.loads(rows[0]['zone_layout'])['zones']) == 2
    assert (tmp_path/'input_ARENA_PREVIEW.png').exists()
    assert (tmp_path/'input_ANNOTATIONVIDEO.mp4').exists()
    assert (tmp_path/'input_ROIVIDEO.mp4').exists()
    assert sizes and set(sizes) == {1280}
    task.pop('arena_calibration')
    task['imgsz'] = 640
    _process_video(Model(),None,dict(device='cpu',name='CPU',kind='cpu'),task,queue.Queue(),0,threading.Event(),dict(batch=2,max_batch=2))
    assert sizes[-1] == 640
    with (tmp_path/'input_CSV.csv').open(encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        assert 'arena_x_cm' not in reader.fieldnames


def test_detection_filter():
    from multi_gpu_worker import _extract_single
    assert _extract_single(result([0,0]), calibration())[0] is None
    assert _extract_single(result([100,75]), calibration())[0] is not None


def test_video_layout_validation(monkeypatch):
    import mouse_pose_suite.common.arena as arena
    frame = np.full((150,200,3),230,np.uint8)
    cv2.rectangle(frame,(20,20),(180,130),(10,10,10),-1)
    monkeypatch.setattr(arena,'background',lambda video, **kwargs:(frame,(200,150),[frame]*3))
    monkeypatch.setattr(arena,'source_signature',lambda video:{})
    validate_video(calibration(), 'test')
    shifted = Calibration(dict(calibration().data,corners=[[30,20],[190,20],[190,130],[30,130]]))
    with pytest.raises(ValueError): validate_video(shifted,'test')


def test_zone_csv_roundtrip_and_invalidation(tmp_path):
    from mouse_pose_suite.tools.zone_csv.view import decode_zone_layout, apply_zones_to_csv
    from mouse_pose_suite.tools.tracker.legacy import classify_point_zone
    from mouse_pose_suite.common.arena import write_summary
    zones = decode_zone_layout(calibration().layout())
    assert classify_point_zone((100,75), zones) == 'Center'
    assert classify_point_zone((21,75), zones) == 'Periphery'
    assert classify_point_zone((0,0), zones) == 'Outside'
    path = tmp_path/'video_CSV.csv'
    write_summary(path,[dict(center_x=100,center_y=75,detected=1)])
    write_summary(tmp_path/'video_ARENA_SUMMARY.csv',[dict(video='/source/video.mp4',center_sec=4)])
    write_summary(tmp_path/'arena_batch_summary.csv',[dict(video='/source/video.mp4',center_sec=4,status='Completed')])
    apply_zones_to_csv(path,zones,fps=30)
    with (tmp_path/'arena_batch_summary.csv').open() as f: row = next(csv.DictReader(f))
    assert row['status'] == 'Invalidated'
    assert row['center_sec'] == ''
    with (tmp_path/'video_ARENA_SUMMARY.csv').open() as f: row = next(csv.DictReader(f))
    assert row['video'] == '/source/video.mp4'


def test_gui_editor_preview():
    from PyQt5.QtWidgets import QApplication
    from mouse_pose_suite.common.arena_dialog import ArenaDialog
    app = QApplication.instance() or QApplication([])
    dialog = ArenaDialog(calibration=calibration().data)
    assert dialog.current().width == 40
    assert dialog.canvas.pixmap() is not None
    dialog.confirm()
    assert dialog.calibration['border_cm'] == 5
    dialog.close()


@pytest.mark.parametrize('crop, metrics', [(False, True), (True, False), (True, True)])
def test_batch_flags_and_preserves_other_results(tmp_path, monkeypatch, crop, metrics):
    import mouse_pose_suite.tools.batch_predict.workers as workers
    import mouse_pose_suite.common.arena as arena
    from mouse_pose_suite.common.arena import write_summary
    good, bad = tmp_path/'good.avi', tmp_path/'bad.avi'
    good.touch(); bad.touch()
    monkeypatch.setattr(workers, 'video_info', lambda path:(200,150,10,10))
    sampled = []
    def background(path, **kwargs):
        sampled.append(path)
        return None, (200, 150), []
    monkeypatch.setattr(arena, 'background', background)
    def validate(cal, path, samples):
        if path == str(bad): raise ValueError('Shifted arena')
        return cal, None
    monkeypatch.setattr(arena,'validate_video',validate)
    monkeypatch.setattr(arena, 'crop_calibration_for_video', lambda path, _, samples: validate(calibration(), path, samples)[0])
    monkeypatch.setattr(workers,'discover_runtime_devices',lambda:([dict(kind='cpu')],{}))
    write_summary(tmp_path/'arena_batch_summary.csv',[dict(video='prior.mp4',status='Completed')])
    options = dict(crop_padding=10 if crop else None, arena_calibration=calibration().data if metrics else None)
    cfg = workers.PredictConfig('model.pt', [str(good), str(bad)], str(tmp_path), **options)
    worker = workers.PredictWorker(cfg)
    def process(videos, *args):
        assert videos == [str(good)]
        if crop:
            assert worker._crop_by_video == {str(good): calibration().data}
        assert bool(worker._arena_by_video) == metrics
        worker._arena_rows.append(dict(video=str(good),status='Completed',center_sec=1))
        return {str(good)},[],10,[{}]
    monkeypatch.setattr(worker,'_run_whole_video_mode',process)
    worker.run()
    assert sampled == [str(good), str(bad)]
    with (tmp_path/'arena_batch_summary.csv').open() as f: rows = {r['video']:r for r in csv.DictReader(f)}
    assert rows[str(bad)]['status'] == 'Needs arena review'
    assert rows[str(good)]['status'] == 'Completed'
    assert rows['prior.mp4']['status'] == 'Completed'
    worker = workers.PredictWorker(workers.PredictConfig('model.pt',[str(good),str(bad)],str(tmp_path)))
    monkeypatch.setattr(worker,'_run_whole_video_mode',lambda videos,*args:(set(videos),[],10,[{}]))
    worker.run()
    with (tmp_path/'arena_batch_summary.csv').open() as f: rows = {r['video']:r for r in csv.DictReader(f)}
    assert rows[str(good)]['status'] == 'Invalidated'
    assert rows['prior.mp4']['status'] == 'Completed'


def test_batch_arena_dialog_round_trips_crop_settings():
    from PyQt5.QtWidgets import QApplication
    from mouse_pose_suite.tools.batch_predict.view import BatchPredictView

    app = QApplication.instance() or QApplication([])
    view = BatchPredictView(None)
    view.crop_enabled.setChecked(True)
    view.crop_padding.setValue(15)
    view.arena_calibration = calibration().data
    dialog = view.arena_dialog('')
    assert dialog.crop_enabled.isChecked()
    assert dialog.crop_padding.value() == 15
    dialog.crop_enabled.setChecked(False)
    view.accept_arena(dialog.current().data)
    assert not view.crop_enabled.isChecked()
    assert not view.arena_enabled.isChecked()


def test_failed_plain_run_does_not_invalidate_arena_results(tmp_path, monkeypatch):
    import mouse_pose_suite.tools.batch_predict.workers as workers
    from mouse_pose_suite.common.arena import write_summary
    video = tmp_path/'video.avi'
    video.touch()
    write_summary(tmp_path/'arena_batch_summary.csv',[dict(video=str(video),status='Completed')])
    monkeypatch.setattr(workers, 'video_info', lambda path:(200,150,10,10))
    monkeypatch.setattr(workers, 'discover_runtime_devices', lambda:([dict(kind='cpu')],{}))
    worker = workers.PredictWorker(workers.PredictConfig('missing.pt',[str(video)],str(tmp_path)))
    def fail(*args):
        raise RuntimeError('failed')
    monkeypatch.setattr(worker, '_run_whole_video_mode', fail)
    worker.run()
    with (tmp_path/'arena_batch_summary.csv').open() as f:
        assert next(csv.DictReader(f))['status'] == 'Completed'

    worker = workers.PredictWorker(workers.PredictConfig('model.pt',[str(video)],str(tmp_path),export_csv=False))
    monkeypatch.setattr(worker, '_run_whole_video_mode', lambda videos,*args:(set(videos),[],10,[{}]))
    worker.run()
    with (tmp_path/'arena_batch_summary.csv').open() as f:
        assert next(csv.DictReader(f))['status'] == 'Completed'


def test_transition_and_no_model_identity_assumption():
    state = Measurements(calibration(),10)
    assert state.update([21,75])[-1] == 'Periphery'
    assert state.update([160,75])[-1] == 'Center'
    assert state.summary()['transitions'] == 1


def test_calibration_in_qt_worker_subprocess():
    """A native stack overflow kills Python, so exercise this in a child process."""
    import os
    from pathlib import Path
    import subprocess
    import sys

    code = """
import numpy as np
from PyQt5.QtCore import QThread
from mouse_pose_suite.common.arena import Calibration
class Worker(QThread):
    def run(self):
        for corners in ([[20,20],[180,20],[180,130],[20,130]],
                        [[35,20],[165,30],[185,130],[10,120]]):
            for _ in range(25):
                cal = Calibration(dict(version=1, image_size=[200,150], corners=corners,
                                       width_cm=40, height_cm=30, border_cm=5))
                mapped = cal.map([100,75])
                import cv2
                restored = cv2.perspectiveTransform(np.float32([[mapped]]), cal.inverse)[0,0]
                assert np.allclose(restored, [100,75], atol=1e-4)
                assert np.isfinite(cal.scaled([400,300]).grid_segments(5)).all()
        print('Worker calibration completed', flush=True)
worker = Worker()
worker.start()
assert worker.wait(10000)
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]),
               PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                            env=env, timeout=20)
    assert result.returncode == 0, result.stderr
    assert 'Worker calibration completed' in result.stdout


def test_lab_preset_and_legacy_review(tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QApplication, QFileDialog
    from mouse_pose_suite.common.arena_dialog import ArenaDialog
    app = QApplication.instance() or QApplication([])
    dialog = ArenaDialog()
    assert dialog.preset.currentData() == 'lab'
    assert all(s.isReadOnly() and s.value() == 91 for s in dialog.spins[:2])
    assert not dialog.spins[2].isReadOnly()
    dialog.apply(calibration().data)
    assert dialog.current().data['preset'] == 'custom'
    assert not dialog.spins[0].isReadOnly()
    dialog.preset.setCurrentIndex(0)
    with pytest.raises(ValueError, match='corners'):
        dialog.current()
    dialog.loaded(np.zeros((150, 200, 3), np.uint8), (200, 150))
    corners = [[35,20],[165,30],[185,130],[10,120]]
    dialog.canvas.points = corners
    path = tmp_path / 'lab.json'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *args: (str(path), ''))
    dialog.save()
    dialog.apply(calibration().data)
    dialog.apply(json.loads(path.read_text()))
    cal = dialog.current()
    assert cal.data['preset'] == 'lab' and cal.border == 5
    np.testing.assert_allclose(cal.corners, corners)
    mapped = np.array([cal.map(p) for p in corners])
    np.testing.assert_allclose(mapped, [[0,0],[91,0],[91,91],[0,91]], atol=1e-5)
    assert np.linalg.norm(mapped[1] - mapped[0]) == pytest.approx(91)
    with pytest.raises(ValueError, match='Lab arena'):
        Calibration(dict(cal.data, width_cm=90))
    with pytest.raises(ValueError, match='Lab arena'):
        Calibration(dict(cal.data, width_cm=97.79))
    dialog.close()


def test_saved_lab_calibration_keeps_original_dimensions(monkeypatch):
    from PyQt5.QtWidgets import QApplication, QMessageBox
    from mouse_pose_suite.common.arena_dialog import ArenaDialog

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(QMessageBox, 'warning', lambda parent, title, message: pytest.fail(message))
    saved = dict(calibration().data, preset='lab', width_cm=97.79, height_cm=97.79)
    dialog = ArenaDialog(calibration=saved)
    restored = dialog.current().scaled([400, 300])
    assert (restored.width, restored.height) == (97.79, 97.79)
    assert restored.data['preset'] == 'lab'
    np.testing.assert_allclose(restored.map([360, 260]), [97.79, 97.79], atol=1e-5)
    dialog.preset.setCurrentIndex(1)
    dialog.preset.setCurrentIndex(0)
    assert all(s.value() == 91 for s in dialog.spins[:2])
    dialog.close()


def test_crop_rectifies_corners_and_restores_points():
    from mouse_pose_suite.common.arena import ArenaCrop

    corners = [[35, 24], [165, 40], [172, 116], [20, 130]]
    cal = Calibration(dict(calibration().data, corners=corners))
    crop = ArenaCrop(cal, 10)
    frame = np.full((150, 200, 3), 220, np.uint8)
    cv2.fillConvexPoly(frame, np.int32(corners), (20, 20, 20))
    image = crop.apply(frame)
    assert image.shape[1::-1] == crop.size
    w, h = crop.size
    edge = np.linalg.norm(np.subtract(corners[2], corners[3]))
    right, bottom = edge, edge * .75
    expected = np.float32([[right*.1, bottom*.1], [right*1.1, bottom*.1],
                           [right*1.1, bottom*1.1], [right*.1, bottom*1.1]])
    np.testing.assert_allclose(crop.to_source(expected), corners, atol=1)
    assert image[h//2, w//2, 0] == 20
    assert image[h//2, 0, 0] == 220
    assert crop.to_source(np.empty((0, 7, 2))).shape == (0, 7, 2)


def test_batch_crop_maps_csv_and_json_back_to_video(tmp_path):
    from mouse_pose_suite.common.arena import ArenaCrop
    from multi_gpu_worker import _process_video

    video = tmp_path / 'crop.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (200, 150))
    writer.write(np.zeros((150, 200, 3), np.uint8))
    writer.release()
    cal = Calibration(dict(calibration().data, corners=[[35, 24], [165, 40], [172, 116], [20, 130]]))
    crop = ArenaCrop(cal, 10)
    x, y = np.array(crop.size) / 2

    class Model:
        def predict(self, frames, **kwargs):
            assert frames[0].shape[1::-1] == crop.size
            data = result([x, y])
            data.boxes.xyxy = Tensor([[x-3, y-3, x+3, y+3]])
            return [data for _ in frames]

    task = dict(video=str(video), output_dir=str(tmp_path), model_path='fake', export_csv=True,
                export_json=True, export_annotated=False, export_raw=False,
                crop_calibration=cal.data, crop_padding=10)
    _process_video(Model(), None, dict(device='cpu', name='CPU', kind='cpu'), task,
                   queue.Queue(), 0, threading.Event(), dict(batch=2, max_batch=2))
    expected = crop.to_source([[x, y]])[0]
    with (tmp_path / 'crop_CSV.csv').open(encoding='utf-8-sig') as f:
        row = next(csv.DictReader(f))
    np.testing.assert_allclose([float(row['center_x']), float(row['center_y'])], expected, atol=1e-4)
    data = json.loads(next(tmp_path.glob('*.json')).read_text())
    detection = data['frames'][0]['detections'][0]
    np.testing.assert_allclose(detection['keypoints_xyc'][0][:2], expected, atol=1e-4)
    assert data['arena_crop']['padding_percent'] == 10


def test_auto_crop_flags_camera_movement(tmp_path):
    from mouse_pose_suite.common.arena import crop_calibration_for_video, source_signature

    video = tmp_path / 'moving.avi'
    polygons = (np.int32([[36, 21], [156, 34], [148, 122], [26, 113]]),
                np.int32([[58, 21], [178, 34], [170, 122], [48, 113]]))
    for moving in (False, True):
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (200, 150))
        assert writer.isOpened()
        for i in range(30):
            frame = np.full((150, 200, 3), 220, np.uint8)
            cv2.fillConvexPoly(frame, polygons[int(moving and i >= 15)], (20, 20, 20))
            writer.write(frame)
        writer.release()
        if not moving:
            cal = crop_calibration_for_video(video)
            np.testing.assert_allclose(cal.corners, polygons[0], atol=4)
            assert cal.width == cal.height
            reference = dict(calibration().data, preset='custom', width_cm=60, height_cm=40)
            custom = crop_calibration_for_video(video, reference)
            assert (custom.width, custom.height, custom.border) == (60, 40, 5)
            np.testing.assert_allclose(custom.corners, polygons[0], atol=4)
        else:
            with pytest.raises(ValueError, match='boundary changes'):
                crop_calibration_for_video(video)
            approved = dict(cal.data, approved_source=source_signature(video))
            with pytest.raises(ValueError, match='boundary changes'):
                crop_calibration_for_video(video, approved)


def test_fixed_camera_selects_table_over_larger_dark_object(tmp_path):
    from mouse_pose_suite.common.arena import crop_calibration_for_video
    video = tmp_path / 'two_tables.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (480, 300))
    corners = [[30, 70], [175, 70], [175, 215], [30, 215]]
    frame = np.full((300, 480, 3), 220, np.uint8)
    cv2.fillConvexPoly(frame, np.int32(corners), (20, 20, 20))
    cv2.rectangle(frame, (240, 35), (465, 260), (20, 20, 20), -1)
    for _ in range(9):
        writer.write(frame)
    writer.release()
    approved = dict(calibration().data, image_size=[480,300], corners=corners, fixed_camera=True)
    detected = crop_calibration_for_video(video, approved)
    np.testing.assert_allclose(detected.corners, corners, atol=4)
    approved['corners'] = [[0,0], [60,0], [60,60], [0,60]]
    with pytest.raises(ValueError):
        crop_calibration_for_video(video, approved)


def test_tracker_one_click_crop_and_manual_fallback(tmp_path, monkeypatch):
    from PyQt5.QtCore import QSettings, QTimer
    from PyQt5.QtWidgets import QApplication, QFileDialog
    from mouse_pose_suite.common import arena_dialog
    from mouse_pose_suite.tools.tracker.view import TrackerView

    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / 'prefs.ini'), QSettings.IniFormat)
    monkeypatch.setattr(arena_dialog, 'camera_settings', lambda: settings)
    video = tmp_path / 'table.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (320, 200))
    frame = np.full((200, 320, 3), 220, np.uint8)
    cv2.rectangle(frame, (75, 20), (235, 180), (10, 10, 10), -1)
    for _ in range(12):
        writer.write(frame)
    writer.release()
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(video), ''))
    view = TrackerView(SimpleNamespace(log_line=lambda *args: None))
    try:
        view.open_video()
        zones = view.preview.zones
        watchdog = QTimer()
        watchdog.setSingleShot(True)
        watchdog.timeout.connect(lambda: app.activeModalWidget().reject() if app.activeModalWidget() else None)
        watchdog.start(3000)
        view.auto_crop.click()
        watchdog.stop()
        assert view.active_arena_crop().padding_percent == 10
        assert view.preview.zones is zones
        assert not view.crop_preview.pixmap().isNull()
        dialog = arena_dialog.ArenaDialog(video=str(video), calibration=view.crop_data, crop_only=True)
        dialog.loader.wait()
        app.processEvents()
        dialog.remember_camera.setChecked(True)
        dialog.confirm()
        assert arena_dialog.camera_reference()['fixed_camera']
        view.auto_crop.click()
        assert view.active_arena_crop() is None

        # A different layout requires review and leaves the corner editor usable.
        shifted = np.full_like(frame, 220)
        cv2.rectangle(shifted, (8, 45), (100, 140), (10, 10, 10), -1)
        dialog = arena_dialog.ArenaDialog(crop_only=True, automatic=True)
        dialog.video = str(tmp_path / 'other.avi')
        (tmp_path / 'other.avi').touch()
        dialog.loaded(shifted, (320, 200), [shifted], [shifted])
        assert not dialog.canvas.isHidden()
        assert not dialog.canvas.points
        assert 'saved camera position' in dialog.status.text()
    finally:
        view.cleanup()
        view.close()


def test_crop_ignores_one_obscured_corner_but_rejects_camera_shift(tmp_path):
    from mouse_pose_suite.common.arena import crop_calibration_for_video

    corners = np.int32([[40, 40], [360, 40], [360, 360], [40, 360]])
    clear = np.full((400, 400, 3), 220, np.uint8)
    cv2.fillConvexPoly(clear, corners, (20, 20, 20))
    obscured = clear.copy()
    cv2.fillConvexPoly(obscured, np.int32([[335, 40], [360, 40], [360, 50]]), (220, 220, 220))
    video = tmp_path / 'samples.mp4'
    crop = crop_calibration_for_video(video, samples=(obscured, (400, 400), [clear, obscured, clear]))
    np.testing.assert_allclose(crop.corners, corners, atol=3)

    moved = np.roll(clear, 20, axis=1)
    with pytest.raises(ValueError, match='boundary changes'):
        crop_calibration_for_video(video, samples=(clear, (400, 400), [clear, moved, moved]))


def test_border_connected_table_uses_visible_edges():
    frame = np.full((400, 400, 3), 200, np.uint8)
    corners = np.int32([[31, 24], [374, 36], [361, 376], [18, 366]])
    cv2.fillConvexPoly(frame, corners, (55, 55, 55))
    # A dark cable joins the tabletop silhouette to the image border.
    cv2.rectangle(frame, (38, 0), (108, 39), (55, 55, 55), -1)
    np.testing.assert_allclose(detect(frame), corners, atol=4)
    # Cropping away an entire side removes the evidence needed to rectify it.
    with pytest.raises(ValueError):
        detect(frame[:, 50:].copy())


def test_aligned_table_preserves_full_frame_only_when_padding_reaches_edges(tmp_path):
    from mouse_pose_suite.common.arena import ArenaCrop, crop_calibration_for_video
    frame = np.full((400, 400, 3), 210, np.uint8)
    frame[14:-14, 14:-14] = 45
    samples = (frame, (400, 400), [frame] * 3)
    cal = crop_calibration_for_video(tmp_path / 'sample', samples=samples)
    crop = ArenaCrop(cal, 10)
    assert crop.full_frame and crop.apply(frame) is frame
    np.testing.assert_array_equal(crop.to_source([[12, 23]]), [[12, 23]])
    assert not ArenaCrop(cal, 0).full_frame
    clipped = frame[25:, 25:]
    with pytest.raises(ValueError):
        crop_calibration_for_video(tmp_path / 'sample', samples=(clipped, (375, 375), [clipped] * 3))
