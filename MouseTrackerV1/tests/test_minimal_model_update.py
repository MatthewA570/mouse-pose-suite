from minimal_model_update import metrics


def test_pose_error_excludes_misses_but_counts_them():
    good = dict(status='ok', tracker_center_error_px=3,
                **{f'tracker_kp{k}_error_px': k + 1 for k in range(7)})
    missed = dict(good, status='missing_detection')
    result = metrics([good, missed])
    assert result['images'] == 2
    assert result['valid_pose_frames'] == 1
    assert result['missing_detections'] == 1
    assert result['mean_keypoint_error_px'] == 4
    assert result['median_center_error_px'] == 3
