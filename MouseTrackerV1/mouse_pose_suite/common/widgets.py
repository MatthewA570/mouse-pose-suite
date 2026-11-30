from PyQt5.QtWidgets import QFrame, QLabel

def h_line():
    w=QFrame(); w.setFrameShape(QFrame.HLine); w.setFrameShadow(QFrame.Sunken); return w

def section_label(text:str):
    w=QLabel(text); w.setObjectName("sectionTitle"); return w
