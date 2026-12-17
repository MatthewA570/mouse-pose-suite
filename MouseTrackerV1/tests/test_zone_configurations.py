import csv
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication, QMessageBox

from mouse_pose_suite.tools.tracker import legacy
from mouse_pose_suite.tools.zone_csv import view as zones


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def rectangle(label='A', bbox=(0, 0, 20, 20), **kwargs):
    return legacy.AnalysisZone(label, 'Rectangle', bbox, **kwargs)


def test_configurations_reuse_tracking_and_preserve_source(tmp_path, monkeypatch):
    monkeypatch.setattr(legacy, 'YOLO', lambda *a, **k: pytest.fail('Zone editing invoked inference'))
    source = tmp_path / 'mouse_CSV.csv'
    rows = [dict(frame_idx=i, center_x=x, center_y=5, detected=d, speed_px_s='1.23',
                 custom='retained', arena_calibration='original')
            for i, (x, d) in enumerate([(5, 1), (50, 1), (5, 0), ('nan', 1), ('bad', 1)])]
    write_csv(source, rows)
    summary = tmp_path / 'mouse_ARENA_SUMMARY.csv'
    batch_summary = tmp_path / 'arena_batch_summary.csv'
    summary.write_text('untouched summary')
    batch_summary.write_text('untouched batch summary')
    original = source.read_bytes()
    for number, layout in enumerate([[rectangle()], [rectangle('B', (40, 0, 60, 20))]], 1):
        output = tmp_path / f'mouse_zones_{number:02}.csv'
        assert zones.apply_zones_to_csv(source, layout, output, fps=10) == (1, 2)
        actual = read_csv(output)
        assert [r['zone'] for r in actual] == (['A', 'Outside'] if number == 1 else ['Outside', 'B']) + ['Missing'] * 3
        for before, after in zip(rows, actual):
            assert all(after[key] == str(value) for key, value in before.items())
        assert zones.load_zone_layout_from_csv(output)[0].label == layout[0].label
        assert actual[0]['zone_layout'] and all(not r['zone_layout'] for r in actual[1:])
    assert source.read_bytes() == original
    assert summary.read_text() == 'untouched summary'
    assert batch_summary.read_text() == 'untouched batch summary'


def test_grouped_overlap_uses_existing_classifier(tmp_path):
    source = tmp_path / 'source.csv'
    write_csv(source, [dict(center_x=5, center_y=5)])
    layout = [rectangle('first'), rectangle('second', group_id='g', group_name='Grouped')]
    output = tmp_path / 'new.csv'
    zones.apply_zones_to_csv(source, layout, output, fps=10)
    assert read_csv(output)[0]['zone'] == legacy.classify_point_zone((5, 5), layout)
    assert zones.load_zone_layout_from_csv(output)[1].group_name == 'Grouped'


def test_destination_protection_and_atomic_failure(tmp_path, monkeypatch):
    source = tmp_path / 'source.csv'
    write_csv(source, [dict(center_x=5, center_y=5)])
    original = source.read_bytes()
    with pytest.raises(ValueError):
        zones.apply_zones_to_csv(source, [rectangle()], source, fps=10)
    alias = tmp_path / 'alias.csv'
    alias.hardlink_to(source)
    with pytest.raises(ValueError):
        zones.apply_zones_to_csv(source, [rectangle()], alias, fps=10)
    output = tmp_path / 'new.csv'
    output.write_text('existing destination')
    summary = zones.zone_summary_path(output)
    summary.write_text('existing summary')
    def fail(*args):
        raise OSError('simulated replacement failure')
    monkeypatch.setattr(zones.os, 'replace', fail)
    with pytest.raises(OSError):
        zones.apply_zones_to_csv(source, [rectangle()], output, fps=10)
    assert output.read_text() == 'existing destination'
    assert summary.read_text() == 'existing summary'
    assert source.read_bytes() == original
    assert not list(tmp_path.glob('*.part'))
    invalid = tmp_path / 'invalid.csv'
    write_csv(invalid, [dict(unrelated=1)])
    with pytest.raises(RuntimeError):
        zones.apply_zones_to_csv(invalid, [rectangle()], tmp_path / 'invalid_output.csv', fps=10)
    assert not list(tmp_path.glob('*.part'))


@pytest.mark.parametrize("export_raw, expected_size", [(True, [40, 30]), (False, [41, 31])])
def test_trimmed_tracker_export_and_legacy_indexing(tmp_path, monkeypatch, app, export_raw, expected_size):
    source = tmp_path / 'mouse.avi'
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
    for _ in range(6):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    calls = []
    def predict(frame, **kwargs):
        calls.append(frame.shape)
        return [None]
    monkeypatch.setattr(legacy, 'YOLO', lambda path: predict)
    monkeypatch.setattr(legacy, 'extract_single_mouse_from_result', lambda *a: (
        np.full((9, 2), 5.), np.ones(9), .9))
    params = dict(video_path=str(source), model_path='stub', start_frame=2, end_frame=4,
                  confirmed_roi=(10, 10, 51, 41), export_csv=True, export_raw=export_raw,
                  export_annotated=False, det_conf=.5, kpt_conf=.5, smoothing=False,
                  zones=[rectangle()], csv_output_path=str(tmp_path / 'mouse_CSV.csv'),
                  raw_output_path=str(tmp_path / 'mouse_ROIVIDEO.mp4'))
    params['grid_calibration'] = zones.Calibration(dict(
        version=1, image_size=[64, 48], corners=[[13, 12], [47, 14], [45, 38], [15, 37]],
        width_cm=30, height_cm=20, border_cm=3))
    worker = legacy.BatchExportWorker(params)
    worker._run_export()
    rows = read_csv(Path(params['csv_output_path']))
    assert [r['frame_idx'] for r in rows] == ['2', '3', '4']
    assert [r['clip_frame_idx'] for r in rows] == ['0', '1', '2']
    assert float(rows[0]['time_sec']) == pytest.approx(.2)
    assert zones.load_zone_layout_from_csv(Path(params['csv_output_path']))[0].label == 'A'
    assert calls == [(31, 41, 3)] * 3
    overlay = zones.CsvOverlayStore(Path(params['csv_output_path']), 3)
    saved = zones.Calibration(json.loads(overlay.zone_calibration_json))
    assert saved.size.tolist() == expected_size
    np.testing.assert_allclose(saved.corners, params['grid_calibration'].corners - [10, 10])
    assert overlay.arena_center is None
    assert overlay.detected.tolist() == [True] * 3
    assert overlay.center[0].tolist() == [5., 5.]
    for row in rows:
        row.pop('clip_frame_idx')
    old = tmp_path / 'legacy.csv'
    write_csv(old, rows)
    assert zones.CsvOverlayStore(old, 3).detected.tolist() == [False, False, True, True, True]
    video = tmp_path / 'unrelated.mp4'
    video.touch()
    assert zones.scan_zone_jobs(str(video), str(old), False, False)[0].csv_path == old


@pytest.fixture
def ctx():
    sent = []
    return SimpleNamespace(handoff=SimpleNamespace(send=lambda *args: sent.append(args)),
                           log_line=lambda *a: None, sent=sent)


def test_tracker_shortcut_success_cancel_and_captured_paths(tmp_path, monkeypatch, ctx, app):
    from mouse_pose_suite.tools.tracker.view import TrackerView
    monkeypatch.setattr(QMessageBox, 'information', lambda *a: None)
    view = TrackerView(ctx)
    raw, csv_path = tmp_path / 'raw.mp4', tmp_path / 'data.csv'
    raw.touch(); csv_path.touch()
    params = dict(raw_output_path=str(raw), csv_output_path=str(csv_path), export_raw=True, export_csv=True)
    view.export_worker = SimpleNamespace(params=params)
    view.on_export_done('Export completed:\nresults')
    assert view.edit_zones.isEnabled()
    view.video_edit.setText('/changed/source')
    view.open_analysis_zones()
    assert ctx.sent[-1] == ('zone_csv', dict(video_path=str(raw), csv_path=str(csv_path)))
    view.set_export_busy(True)
    view.export_worker = SimpleNamespace(params=params)
    view.on_export_done('Export canceled.')
    assert not view.edit_zones.isEnabled()
    view.export_worker = SimpleNamespace(params=dict(params, export_raw=False))
    view.on_export_done('Export completed:\nresults')
    assert not view.edit_zones.isEnabled()
    view.cleanup()
    view.deleteLater()


def test_batch_shortcut_selects_only_completed_run(tmp_path, ctx, app):
    from mouse_pose_suite.tools.batch_predict.view import BatchPredictView
    view = BatchPredictView(ctx)
    for name in ('one', 'two'):
        (tmp_path / f'{name}_ROIVIDEO.mp4').touch()
        (tmp_path / f'{name}_CSV.csv').touch()
    cfg = SimpleNamespace(output_dir=str(tmp_path), videos=['/input/one.mp4', '/input/two.mp4'], export_csv=True, export_raw=True)
    view.worker = SimpleNamespace(cfg=cfg, completed_videos=cfg.videos)
    view._done(True, 'completed')
    view.p_out.edit.setText('/changed/output')
    view.open_analysis_zones()
    assert ctx.sent[-1][1]['pairs'] == [(str(tmp_path / f'{n}_ROIVIDEO.mp4'), str(tmp_path / f'{n}_CSV.csv')) for n in ('one', 'two')]
    # A failed completion must clear any earlier successful result.
    view._done(False, 'failed')
    assert not view.edit_zones.isEnabled()
    cfg.export_raw = False
    view._done(True, 'completed without raw video')
    assert not view.edit_zones.isEnabled()
    cfg.export_raw = True
    view.worker.completed_videos = ['/input/one.mp4']
    view._done(True, 'completed with one skipped input')
    assert len(view._zone_pairs) == 1
    view.worker = None
    view.deleteLater()


def test_editor_handoffs_save_variants_and_overwrite_prompt(tmp_path, monkeypatch, ctx, app):
    monkeypatch.setattr(legacy, 'YOLO', lambda *a, **k: pytest.fail('Zone editor invoked inference'))
    ctx.recent = SimpleNamespace(remember_path=lambda *a: None)
    monkeypatch.setattr(QMessageBox, 'information', lambda *a: None)
    warnings = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: warnings.append(a))
    view = zones.ZoneCsvView(ctx)
    # Avoid decoding in this UI test; video alignment is exercised by the export test.
    monkeypatch.setattr(view, '_open_video', lambda *a: None)
    monkeypatch.setattr(view, '_show_frame', lambda *a: None)
    video = tmp_path / 'mouse.mp4'
    video.touch()
    source = tmp_path / 'mouse_CSV.csv'
    other = tmp_path / 'other_CSV.csv'
    for path, label in ((source, 'Original'), (other, 'Other')):
        write_csv(path, [dict(center_x=5, center_y=5, detected=1,
                              zone_layout=zones.encode_zone_layout([rectangle(label)]))])
    view.receive_handoff(SimpleNamespace(data=dict(video_path=str(video), csv_path=str(source))))
    assert view.current_job().csv_path == source
    assert view.canvas.zones[0].label == 'Original'
    original = source.read_bytes()
    view.canvas.zones = [rectangle('Edited')]
    suggestions = []
    output = tmp_path / 'mouse_CSV_zones_01.csv'
    def save_dialog(*args, **kwargs):
        suggestions.append(Path(args[2]).name)
        return str(output), 'CSV (*.csv)'
    monkeypatch.setattr(zones.QFileDialog, 'getSaveFileName', save_dialog)
    view._save_configuration_as()
    assert suggestions[-1] == 'mouse_CSV_zones_01.csv'
    assert read_csv(output)[0]['zone'] == 'Edited'
    assert float(read_csv(zones.zone_summary_path(output))[0]['time_sec']) == pytest.approx(1 / view.fps)
    assert view.current_job().csv_path == source
    assert source.read_bytes() == original
    # Existing destination requires an affirmative choice; declining preserves it.
    view.canvas.zones = [rectangle('Another')]
    monkeypatch.setattr(QMessageBox, 'question', lambda *a: QMessageBox.No)
    view._save_configuration_as()
    assert suggestions[-1] == 'mouse_CSV_zones_02.csv'
    assert read_csv(output)[0]['zone'] == 'Edited'
    monkeypatch.setattr(QMessageBox, 'question', lambda *a: QMessageBox.Yes)
    view._save_configuration_as()
    assert read_csv(output)[0]['zone'] == 'Another'
    output = source
    view._save_configuration_as()
    assert warnings and source.read_bytes() == original
    # Replacing the pair list must not cache the previous file's edits onto the new file.
    view.receive_handoff(SimpleNamespace(data={'pairs': [(str(video), str(other))]}))
    assert view.current_job().csv_path == other
    assert view.canvas.zones[0].label == 'Other'
    view.cleanup()
    view.deleteLater()


def test_open_previous_analysis_in_fresh_editor(tmp_path, monkeypatch, ctx, app):
    monkeypatch.setattr(legacy, 'YOLO', lambda *a, **k: pytest.fail('Import invoked inference'))
    ctx.recent = SimpleNamespace(remember_path=lambda *a: None)
    video = tmp_path / 'previous_ROIVIDEO.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
    writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    source = tmp_path / 'saved_configuration.csv'
    write_csv(source, [dict(frame_idx=0, center_x=5, center_y=5, detected=1,
                           zone_layout=zones.encode_zone_layout([rectangle('Saved')]))])
    original = source.read_bytes()
    view = zones.ZoneCsvView(ctx)
    assert view.video_mode.currentIndex() == view.csv_mode.currentIndex() == 1
    assert view.scan_btn.text() == 'Open Results'
    view.video_edit.setText(str(video))
    view.csv_edit.setText(str(source))
    view.scan_btn.click()
    assert view.current_job().csv_path == source
    assert view.current_frame_bgr is not None
    assert view.canvas.zones[0].label == 'Saved'
    assert view.overlay.center[0].tolist() == [5., 5.]
    assert source.read_bytes() == original
    view.video_mode.setCurrentIndex(0)
    assert view.csv_mode.currentIndex() == 0
    assert view.scan_btn.text() == 'Scan / Pair by Name'
    view.cleanup()
    view.deleteLater()


def test_roi_time_summary_counts_missing_outside_groups_and_zero_zones(tmp_path):
    source = tmp_path / 'tracking.csv'
    rows = [dict(frame_idx=i + 100, center_x=x, center_y=5, detected=d)
            for i, (x, d) in enumerate([(5, 1), (15, 1), (50, 1), (5, 0), ('nan', 1)])]
    write_csv(source, rows)
    original = source.read_bytes()
    layout = [rectangle('A', (0, 0, 10, 10), group_name='Together'),
              rectangle('B', (10, 0, 20, 10), group_name='Together'),
              rectangle('Never entered', (70, 0, 80, 10)),
              rectangle('Disabled', enabled=False)]
    output = tmp_path / 'variant.csv'
    zones.apply_zones_to_csv(source, layout, output, fps=2.5)
    summary = {r['zone']: r for r in read_csv(zones.zone_summary_path(output))}
    assert set(summary) == {'Together', 'Never entered', 'Outside', 'Missing'}
    assert summary['Together']['frames'] == '2'
    assert float(summary['Together']['time_sec']) == pytest.approx(.8)
    assert float(summary['Together']['percent_valid']) == pytest.approx(200 / 3)
    assert float(summary['Together']['percent_analyzed']) == 40
    assert float(summary['Never entered']['time_sec']) == 0
    assert float(summary['Outside']['time_sec']) == .4
    assert float(summary['Missing']['time_sec']) == .8
    assert summary['Missing']['percent_valid'] == ''
    assert sum(float(r['time_sec']) for r in summary.values()) == 2
    assert sum(float(r['percent_analyzed']) for r in summary.values()) == 100
    assert source.read_bytes() == original
    # Summary spreadsheets must never be mistaken for tracking inputs.
    assert zones._collect_csv_candidates(str(tmp_path), True) == [source, output]
    assert not zones._collect_csv_candidates(str(zones.zone_summary_path(output)), False)


@pytest.mark.parametrize('fps', [0, -1, float('nan'), float('inf')])
def test_roi_time_summary_rejects_unknown_frame_rate(tmp_path, fps):
    source = tmp_path / 'source.csv'
    write_csv(source, [dict(center_x=5, center_y=5)])
    original = source.read_bytes()
    with pytest.raises(ValueError, match='frame rate'):
        zones.apply_zones_to_csv(source, [rectangle()], fps=fps)
    assert source.read_bytes() == original
    assert not zones.zone_summary_path(source).exists()


@pytest.mark.parametrize('indices', [[0, 2], [0, 0], [1, 0], [-1, 0], [0, .5], [0, 'bad']])
def test_roi_time_summary_rejects_invalid_or_gapped_rows(tmp_path, indices):
    source = tmp_path / 'source.csv'
    write_csv(source, [dict(frame_idx=i, center_x=5, center_y=5) for i in indices])
    original = source.read_bytes()
    with pytest.raises(ValueError):
        zones.apply_zones_to_csv(source, [rectangle()], fps=30)
    assert source.read_bytes() == original
    assert not zones.zone_summary_path(source).exists()
    assert not list(tmp_path.glob('*.part'))


def test_roi_time_summary_all_missing_and_in_place_recalculation(tmp_path):
    source = tmp_path / 'source.csv'
    write_csv(source, [dict(clip_frame_idx=i, center_x=5, center_y=5, detected=0) for i in range(2)])
    zones.apply_zones_to_csv(source, [rectangle()], fps=4)
    summary = {r['zone']: r for r in read_csv(zones.zone_summary_path(source))}
    assert summary['Missing']['time_sec'] == '0.5'
    assert all(r['percent_valid'] == '' for r in summary.values())
    write_csv(source, [dict(clip_frame_idx=i, center_x=5, center_y=5, detected=1) for i in range(2)])
    zones.apply_zones_to_csv(source, [rectangle('B')], fps=4)
    summary = {r['zone']: r for r in read_csv(zones.zone_summary_path(source))}
    assert 'A' not in summary and summary['B']['time_sec'] == '0.5'
    assert summary['B']['percent_valid'] == '100.0'


def test_roi_summary_commit_failure_reports_saved_csv(tmp_path, monkeypatch):
    source = tmp_path / 'source.csv'
    write_csv(source, [dict(center_x=5, center_y=5)])
    output = tmp_path / 'variant.csv'
    replace = zones.os.replace
    def fail_summary(src, dest):
        if Path(dest) == zones.zone_summary_path(output):
            raise OSError('summary is locked')
        replace(src, dest)
    monkeypatch.setattr(zones.os, 'replace', fail_summary)
    with pytest.raises(RuntimeError, match='Tracking CSV saved.*summary could not be saved'):
        zones.apply_zones_to_csv(source, [rectangle()], output, fps=30)
    assert read_csv(output)[0]['zone'] == 'A'
    assert not list(tmp_path.glob('*.part'))


def test_trajectory_preserves_frame_extent_and_tracking_gaps(tmp_path):
    source = tmp_path / 'track.csv'
    write_csv(source, [dict(frame_idx=i, center_x=x, center_y=4, detected=d)
                       for i, x, d in [(0, 2, 1), (1, 3, 1), (3, 5, 0),
                                       (4, 'nan', 1), (5, 90, 1), (6, 8, 1)]])
    store = zones.CsvOverlayStore(source)
    figure = store.trajectory_figure(20, 10)
    ax = figure.axes[0]
    trace, start, end = ax.lines
    np.testing.assert_equal(trace.get_xdata(), [2, 3, np.nan, np.nan, np.nan, np.nan, 8])
    assert (start.get_xdata()[0], end.get_xdata()[0]) == (2, 8)
    assert ax.get_xlim() == (0, 20) and ax.get_ylim() == (10, 0)
    figure.savefig(tmp_path / 'trace.png')
    assert cv2.imread(str(tmp_path / 'trace.png')) is not None
    store.detected[:] = False
    with pytest.raises(ValueError, match='No detected'):
        store.trajectory_figure(20, 10)

def test_oft_grid_center_and_configuration_round_trip(tmp_path, monkeypatch, ctx, app):
    ctx.recent = SimpleNamespace(remember_path=lambda *args: None)
    video = tmp_path / 'floor.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
    for _ in range(2):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    cal = zones.Calibration(dict(version=1, image_size=[64, 48], width_cm=50,
                                 height_cm=40, border_cm=5,
                                 corners=[[4, 5], [61, 7], [53, 45], [9, 44]]))
    # Map points on opposite sides of the left center boundary into the tilted video.
    points = cv2.perspectiveTransform(np.float32([[[5.1, 20], [4.9, 20]]]), cal.inverse)[0]
    source = tmp_path / 'batch.csv'
    existing = rectangle('Other', (0, 0, 2, 2))
    write_csv(source, [dict(center_x=x, center_y=y, zone_layout=zones.encode_zone_layout([existing]),
                            arena_calibration=json.dumps(cal.data)) for x, y in points])
    view = zones.ZoneCsvView(ctx)
    def open_csv(path):
        view.receive_handoff(SimpleNamespace(data=dict(video_path=str(video), csv_path=str(path))))
    open_csv(source)
    assert view.show_grid.isChecked() and view.grid_spacing.value() == 5
    np.testing.assert_allclose(view.canvas.arena_grid_segments, cal.grid_segments(5))
    np.testing.assert_allclose(view.canvas.arena_center_preview, cal.polygons()[0])
    view.canvas.arena_grid_offset = (2, 3)
    rendered = view.canvas.grab().toImage()
    edge = cal.polygons()[0][:2].mean(axis=0)
    x, y = map(round, view.canvas.img_to_view(*(edge - [2, 3])))
    view.canvas.arena_grid_offset = (0, 0)
    pixels = [rendered.pixelColor(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    assert any(color.green() > 180 and color.red() < 150 for color in pixels)
    assert '40 × 30 cm' in view.arena_info.text()
    assert [z.label for z in view.canvas.zones] == ['Other']
    view.grid_spacing.setValue(10)
    np.testing.assert_allclose(view.canvas.arena_grid_segments, cal.grid_segments(10))
    view.new_zone.click()
    assert view.canvas.zone_draw_enabled
    view.apply_center.click()
    assert not view.new_zone.isChecked() and not view.canvas.zone_draw_enabled
    view.apply_center.click()
    assert [z.zone_id for z in view.canvas.zones] == ['arena-0', existing.zone_id]
    np.testing.assert_allclose(view.canvas.zones[0].points, cal.polygons()[0])
    view.grid_spacing.setValue(0.01)
    assert not view.canvas.arena_grid_label and not len(view.canvas.arena_grid_segments)
    view.grid_spacing.setValue(5)
    view.show_grid.setChecked(False)
    assert not view.canvas.arena_grid_label
    assert not len(view.canvas.arena_grid_segments)
    out = tmp_path / 'layout.csv'
    monkeypatch.setattr(zones.QFileDialog, 'getSaveFileName', lambda *a, **kw: (str(out), 'CSV'))
    monkeypatch.setattr(QMessageBox, 'information', lambda *a: None)
    view._save_configuration_as()
    assert [row['zone'] for row in read_csv(out)] == ['Center', 'Outside']
    other = tmp_path / 'legacy.csv'
    write_csv(other, [dict(center_x=5, center_y=5, arena_calibration=json.dumps(
        dict(cal.data, image_size=[128, 96])))])
    open_csv(other)
    assert view.arena_setup.isEnabled() and not view.apply_center.isEnabled()
    assert not len(view.canvas.arena_grid_segments)
    assert "Saved dimensions differ" in view.arena_info.text()
    def confirm_setup(dialog):
        dialog.loader.wait()
        app.processEvents()
        assert dialog.video == str(video)
        dialog.apply(dict(cal.data, border_cm=8))
        dialog.confirm()
        return dialog.result()
    monkeypatch.setattr(zones.ArenaDialog, 'exec_', confirm_setup)
    view.new_zone.click()
    view.arena_setup.click()
    assert not view.new_zone.isChecked() and not view.canvas.zone_draw_enabled
    assert view.calibration.border == 8
    assert view.apply_center.isEnabled() and not view.canvas.zones
    open_csv(out)
    assert view.calibration.border == 5
    np.testing.assert_allclose(view.canvas.zones[0].points, view.canvas.arena_center_preview)
    open_csv(other)
    assert view.calibration.border == 8  # Unsaved setup survives switching files.
    view.apply_center.click()
    monkeypatch.setattr(QMessageBox, 'question', lambda *a: QMessageBox.Yes)
    view._save_configuration_as()  # Overwrite the previously opened out.csv.
    open_csv(out)
    assert view.calibration.border == 8
    assert [z.label for z in view.canvas.zones] == ['Center']
    write_csv(out, [dict(center_x=5, center_y=5, zone_layout=zones.encode_zone_layout([existing]))])
    view.receive_handoff(SimpleNamespace(data={'pairs': [(video, out)]}))
    assert view.calibration is None and view.canvas.zones[0].zone_id == existing.zone_id
    view.cleanup()
    view.deleteLater()


def test_overlay_rejects_excessive_offsets(tmp_path):
    path = tmp_path / "frames.csv"
    write_csv(path, [dict(frame_idx=1_000_002)])
    with pytest.raises(ValueError, match="Frame range"):
        zones.CsvOverlayStore(path)


def test_zone_exports_escape_text_but_keep_layout(tmp_path):
    path = tmp_path / "frames.csv"
    write_csv(path, [dict(frame_idx=0, center_x=5, center_y=5, note="+text")])
    zones.apply_zones_to_csv(path, [rectangle("=1+1")], fps=30)
    row = read_csv(path)[0]
    assert row["zone"] == "'=1+1" and row["note"] == "'+text"
    assert zones.load_zone_layout_from_csv(path)[0].label == "=1+1"
    assert "'=1+1" in {r["zone"] for r in read_csv(zones.zone_summary_path(path))}
