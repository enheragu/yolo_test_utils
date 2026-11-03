#!/usr/bin/env python3
# encoding: utf-8

"""
    Combobox that switches the checkbox widgets of a tab between the training runs and the tagged
    re-validations of those same trainings (cross_kaist, cross_llvip, mono_lwir, mono_visible,
    dist75...). See dataset_manager for how those runs are discovered and keyed.
"""

from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QWidget

from utils import log
from GUI.dataset_manager import val_tag_from_key

TRAINING_VIEW = "training"   # plain trainings and their in-domain validation (default view)
ALL_VIEW = "all"             # trainings + every tagged re-validation at once


class ValTagSelector(QWidget):
    """Selector of the validation view shown by a tab.

    The entries offered are built from what is actually on disk (DataSetHandler.getValTags()), so a
    new re-validation campaign needs no change here. Switching the view rebuilds the checkboxes of
    every widget given in `checkbox_widgets`.
    """

    def __init__(self, dataset_handler, checkbox_widgets, on_change=None):
        super().__init__()

        self.dataset_handler = dataset_handler
        self.checkbox_widgets = checkbox_widgets
        self.on_change = on_change

        self.combobox = QComboBox()
        self.combobox.addItems([TRAINING_VIEW] + dataset_handler.getValTags() + [ALL_VIEW])
        self.combobox.setCurrentIndex(0)
        self.combobox.setToolTip(
            "Which validation to review: 'training' = the validation stored with each training; a "
            "tag (cross_*, mono_*, dist*) = the re-validation of those same models under that "
            "condition; 'all' = everything at once (tagged sets are listed as '<model>@<tag>')")
        self.combobox.currentTextChanged.connect(self._apply)

        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QLabel("Validation:"))
        layout.addWidget(self.combobox)
        self.setLayout(layout)

    def currentTags(self):
        """Validation tags currently listed by the checkbox widgets."""
        return self._tags_for(self.combobox.currentText())

    def _tags_for(self, view):
        if view == TRAINING_VIEW:
            return (None,)
        if view == ALL_VIEW:
            return tuple([None] + self.dataset_handler.getValTags())
        return (view,)

    def _apply(self, view):
        tags = self._tags_for(view)
        for widget in self.checkbox_widgets:
            if widget is None:
                continue
            widget.setValTags(tags)
            widget.update_checkboxes()
        log(f"[{self.__class__.__name__}] Validation view set to '{view}' (tags={tags}).")
        if self.on_change:
            self.on_change()

    def ensureKeysVisible(self, keys):
        """Switch the view so every given dataset/group key is listed (used when loading presets).

        A preset may select tagged keys ('<model>@<tag>/<rep>') that the default 'training' view
        hides; without this the selection would silently apply to nothing.
        """
        tags = {val_tag_from_key(key) for key in keys}
        if not tags or tags <= set(self.currentTags()):
            return
        # a single kind of entry -> its own view; a mix of trainings and tags -> show everything
        view = ALL_VIEW
        if len(tags) == 1:
            only = next(iter(tags))
            view = TRAINING_VIEW if only is None else only
        index = self.combobox.findText(view)
        self.combobox.setCurrentIndex(index if index >= 0 else self.combobox.findText(ALL_VIEW))
