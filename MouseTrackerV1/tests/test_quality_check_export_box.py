from mouse_pose_suite.tools.quality_check.convert import _yolo_line


def test_nine_point_export_keeps_tail_points_out_of_detection_box():
    points = [(40, 40), (42, 40), (38, 40), (40, 42), (44, 44), (36, 44), (40, 48),
              (70, 48), (95, 48)]
    record = dict(width=100, height=100, labels=[str(i) for i in range(9)],
                  coords={'mouse1': {'x': [x for x, _ in points], 'y': [y for _, y in points]}})
    values = list(map(float, _yolo_line(record, 'mouse1', 9, 2).split()))
    assert len(values) == 32
    assert values[0] == 0
    assert values[3] == .12  # seven body points plus 2 px padding on each side
    assert values[4] == .12
    assert values[-3:] == [.95, .48, 2]  # tail-end supervision is preserved


def test_review_box_matches_export_box():
    from mouse_pose_suite.tools.label_editor.mujan_io import bbox_from_record

    points = [(40, 40), (42, 40), (38, 40), (40, 42), (44, 44), (36, 44), (40, 48),
              (70, 48), (95, 48)]
    record = dict(width=100, height=100, labels=[str(i) for i in range(9)],
                  coords={'mouse1': {'x': [x for x, _ in points], 'y': [y for _, y in points]}})
    x1, y1, x2, y2 = bbox_from_record(record, 2)
    values = list(map(float, _yolo_line(record, 'mouse1', 9, 2).split()))
    cx, cy, w, h = values[1:5]
    assert (x1, y1, x2, y2) == ((cx - w/2)*100, (cy - h/2)*100,
                                (cx + w/2)*100, (cy + h/2)*100)
