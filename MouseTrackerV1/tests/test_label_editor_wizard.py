import json
from types import SimpleNamespace

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QImage
from PyQt5.QtWidgets import QApplication

from mouse_pose_suite.tools.label_editor.project import LabelProject
from mouse_pose_suite.tools.label_editor.view import LabelEditorView


def test_wizard_and_mouse_selection_do_not_reload_recursively(tmp_path):
    app = QApplication.instance() or QApplication([])
    item = tmp_path / 'items' / 'event_00'
    (item / 'frames').mkdir(parents=True)
    image = QImage(64, 64, QImage.Format_RGB32)
    image.fill(Qt.white)
    assert image.save(str(item / 'frames' / 'frame.jpg'))
    record = dict(filename='frame.jpg', width=64, height=64,
                  labels=[f'keypoint {i}' for i in range(9)], coords={})
    (item / 'annotations.json').write_text(json.dumps([record]))

    view = LabelEditorView(SimpleNamespace(log_line=lambda *args: None))
    view.project = LabelProject(tmp_path)
    view.item_index = 0
    view._load_frame()
    view.start_wizard()
    assert view.wizard_mouse == 'mouse1'
    view._canvas_click(int(Qt.LeftButton), 20, 20)
    assert view.current_record()['coords']['mouse1']['x'][0] == 20
    view.finish_wizard()

    view.start_wizard()
    assert view.wizard_mouse == 'mouse2'
    view.finish_wizard()
    view.mouse_combo.setCurrentText('mouse1')
    assert view.selected_mouse == 'mouse1'
    view.mouse_combo.setCurrentText('mouse2')
    assert view.selected_mouse == 'mouse2'
    view.save_all()
    saved = json.loads((item / 'annotations.json').read_text())
    assert set(saved[0]['coords']) == {'mouse1', 'mouse2'}
    view.cleanup()
