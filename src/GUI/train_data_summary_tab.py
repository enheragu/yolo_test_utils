#!/usr/bin/env python3
# encoding: utf-8
"""
    Defines a Qt tab view with all plot available to compare between different training runs
"""
import os

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeySequence, QAction
from PyQt6.QtWidgets import QHBoxLayout, QWidget, QScrollArea, QSizePolicy, QVBoxLayout, QTextEdit

from utils import parseYaml
from utils import log, bcolors


class TrainDataSummary(QWidget):
    def __init__(self, dataset_handler):
        super().__init__()

        self.dataset_handler = dataset_handler

        self.layout = QVBoxLayout()
        self.setLayout(self.layout)

        summary_text = self.dataset_handler.get_training_data_summary()
        
        self.text_edit = QTextEdit()
        self.text_edit.setReadOnly(True)
        self.text_edit.setText(summary_text)
        self.layout.addWidget(self.text_edit)

    def refresh(self):
        summary_text = self.dataset_handler.get_training_data_summary()
        self.text_edit.setText(summary_text)