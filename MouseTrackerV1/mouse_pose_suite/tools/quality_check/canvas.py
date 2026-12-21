from __future__ import annotations

from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QWidget

from ...common import styles
from ...common.labels import detect_schema_from_kpt_count
from ..label_editor.mujan_io import bbox_from_record, get_point, mouse_keys, record_labels


class QualityCanvas(QWidget):
    imageClicked=pyqtSignal(float,float)
    def __init__(self,parent=None):
        super().__init__(parent)
        self.setMinimumSize(240, 180)
        self.image = QImage()
        self.pix = QPixmap()
        self.record = None
        self.selected_kpt = 0
        self.edit_mode = False
        self.show_bbox = True
        self.show_skeleton = True
        self.show_hud = True
        self.show_labels = True
        self.bbox_padding = 8

    def set_data(self,image,record): self.image=image.copy() if not image.isNull() else QImage(); self.pix=QPixmap.fromImage(self.image) if not self.image.isNull() else QPixmap(); self.record=record; self.update()
    def _tr(self):
        if self.image.isNull():return 1,0,0
        s=min(self.width()/max(1,self.image.width()),self.height()/max(1,self.image.height())); return s,(self.width()-self.image.width()*s)/2,(self.height()-self.image.height()*s)/2
    def paintEvent(self,e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(styles.colors.window))
        if self.image.isNull():
            p.setPen(QColor(styles.colors.secondary))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Open a project to begin")
            return
        s,ox,oy=self._tr(); p.drawPixmap(QRectF(ox,oy,self.image.width()*s,self.image.height()*s),self.pix,QRectF(self.pix.rect()))
        rec=self.record or {}; labels=record_labels(rec)
        if self.show_bbox:
            bb=bbox_from_record(rec,self.bbox_padding)
            if bb:
                x1,y1,x2,y2=bb;p.setPen(QPen(QColor(255,200,70),2));p.setBrush(Qt.NoBrush);p.drawRect(QRectF(ox+x1*s,oy+y1*s,(x2-x1)*s,(y2-y1)*s))
        for mk in mouse_keys(rec):
            pts=[get_point(rec,mk,i) for i in range(len(labels))]; schema=detect_schema_from_kpt_count(len(pts))
            if self.show_skeleton:
                p.setPen(QPen(QColor(80,160,255),2))
                for a,b in schema.skeleton:
                    if a<len(pts) and b<len(pts) and pts[a] and pts[b]:p.drawLine(QPointF(ox+pts[a][0]*s,oy+pts[a][1]*s),QPointF(ox+pts[b][0]*s,oy+pts[b][1]*s))
            for i,pt in enumerate(pts):
                if not pt:continue
                x,y=ox+pt[0]*s,oy+pt[1]*s; p.setBrush(QColor(80,235,145));p.setPen(Qt.NoPen);p.drawEllipse(QPointF(x,y),5,5)
                if self.show_labels:p.setPen(QColor("#ffffff"));p.drawText(QPointF(x+7,y-5),labels[i] if i<len(labels) else str(i+1))
        if self.show_hud:
            p.setPen(QColor("#ffffff")); p.drawText(QRectF(12,12,self.width()-24,24),Qt.AlignLeft|Qt.AlignVCenter,"EDIT" if self.edit_mode else "REVIEW")
    def mousePressEvent(self,e):
        if not self.edit_mode or e.button()!=Qt.LeftButton or self.image.isNull():return
        s,ox,oy=self._tr(); x=(e.x()-ox)/s;y=(e.y()-oy)/s
        if 0<=x<self.image.width() and 0<=y<self.image.height():self.imageClicked.emit(float(x),float(y))
