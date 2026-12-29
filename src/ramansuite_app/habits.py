"""What this user usually chooses, learned by watching (Habits.m).

Every named control is watched through the signal a person's action sends
(a choice made, a field left, a box ticked), never what code does, and
each value is counted against that control. Old choices decay: each new
observation is worth 1 and everything before it is multiplied by DECAY, so
changing your mind is enough to change the habit.

At start-up a control is filled in only when it has been chosen the same
way at least MINCOUNT times and in at least MAJORITY of its choices; a
project's own saved settings are restored after this and win. Nothing that
describes a dataset rather than the person (SKIP) is learned.
"""

from __future__ import annotations

import pandas as pd
from PySide6.QtWidgets import (QAbstractButton, QCheckBox, QComboBox, QDoubleSpinBox, QLineEdit,
                               QSpinBox)

from . import prefs

PREF = "Habits"
DECAY = 0.85
MINCOUNT = 3
MAJORITY = 0.5
SKIP = {"folder", "pattern", "fitSpectrum", "fitSource", "correctSource", "srcCorrect", "srcDark",
        "srcSi", "srcFilter", "srcBaseline", "srcBose", "srcNorm", "darkFile", "siFile", "whiteFile",
        "whiteDarkFile", "calOffset", "projectPath", "context", "trendTerm", "trendQty", "trendVar",
        "figVar", "phTerm", "trackTerm", "anTerm", "fitLo", "fitHi", "bgLo", "bgHi", "figLo", "figHi",
        "phTmin", "phTmax", "phOmega0", "corrSpectrum", "figName", "figTitle", "figXLabel",
        "figYLabel", "figCbLabel", "phRefT", "swLo", "swHi", "anLo", "anHi", "anExpr", "phWeightSrc",
        "resWG", "figOffset", "figXFrom", "figXTo", "figYFrom", "figYTo"}


def store() -> dict:
    H = prefs.get(PREF, {})
    return H if isinstance(H, dict) else {}


def encode(w):
    """(value as text, type) of a control, or ("", "") when it is not worth counting."""
    if isinstance(w, QCheckBox) or (isinstance(w, QAbstractButton) and w.isCheckable()):
        return ("true" if w.isChecked() else "false"), "logical"
    if isinstance(w, (QSpinBox, QDoubleSpinBox)):
        return repr(float(w.value())), "double"
    if isinstance(w, QComboBox):
        d = w.currentData()
        v = d if isinstance(d, str) and d else w.currentText()
        return (str(v), "string") if v else ("", "")
    if isinstance(w, QLineEdit):
        v = w.text()
        return (v, "string") if v else ("", "")
    return "", ""


def confident(e: dict):
    w = e.get("Weight") or []
    if not w:
        return "", False
    i = max(range(len(w)), key=lambda k: w[k])
    ok = e.get("N", 0) >= MINCOUNT and w[i] / sum(w) >= MAJORITY
    return e["Value"][i], ok


class Habits:
    def __init__(self, app):
        self.app = app
        self.learning = bool(prefs.get("Learn", True))
        self.watched: set[str] = set()

    def start(self) -> int:
        """Fill the window in from what is known, then watch it, in that
        order, so what is put in is not counted as a choice."""
        n = self.apply_to()
        self.watch()
        return n

    def watchable(self, name: str) -> bool:
        return name in self.app.ctrl and name not in SKIP

    def watch(self) -> None:
        for name, w in self.app.ctrl.items():
            if name in self.watched or not self.watchable(name):
                continue
            cb = (lambda *_, n=name: self.on_changed(n))
            if isinstance(w, QComboBox):
                w.activated.connect(cb)
            elif isinstance(w, (QSpinBox, QDoubleSpinBox, QLineEdit)):
                w.editingFinished.connect(cb)
            elif isinstance(w, QAbstractButton):
                w.clicked.connect(cb)
            else:
                continue
            self.watched.add(name)

    def on_changed(self, name: str) -> None:
        if not self.learning or not self.watchable(name):
            return
        v, typ = encode(self.app.ctrl[name])
        if not typ:
            return
        H = store()
        e = H.get(name)
        if not e or e.get("Type") != typ:
            e = dict(Value=[], Weight=[], Type=typ, N=0)
        e["Weight"] = [w * DECAY for w in e["Weight"]]
        if v in e["Value"]:
            e["Weight"][e["Value"].index(v)] += 1
        else:
            e["Value"].append(v)
            e["Weight"].append(1.0)
        e["N"] = e.get("N", 0) + 1
        keep = [i for i, w in enumerate(e["Weight"]) if w > 0.05]
        e["Value"] = [e["Value"][i] for i in keep]
        e["Weight"] = [e["Weight"][i] for i in keep]
        H[name] = e
        prefs.set(PREF, H)

    def apply_to(self) -> int:
        if not self.learning:
            return 0
        n = 0
        for name, e in store().items():
            if not self.watchable(name):
                continue
            v, ok = confident(e)
            if ok and self.set_value(self.app.ctrl[name], v, e.get("Type", "")):
                n += 1
        return n

    @staticmethod
    def set_value(w, v: str, typ: str) -> bool:
        try:
            if typ == "double":
                x = float(v)
                if isinstance(w, QSpinBox):
                    if not w.minimum() <= x <= w.maximum():
                        return False
                    w.setValue(int(x))
                elif isinstance(w, QDoubleSpinBox):
                    if not w.minimum() <= x <= w.maximum():
                        return False
                    w.setValue(x)
                else:
                    return False
            elif typ == "logical":
                w.setChecked(v == "true")
            elif isinstance(w, QComboBox):
                i = w.findData(v)
                if i < 0:
                    i = w.findText(v)
                if i < 0:
                    return False            # no longer one of the choices
                w.setCurrentIndex(i)
            elif isinstance(w, QLineEdit):
                w.setText(v)
            else:
                return False
            return True
        except (TypeError, ValueError, RuntimeError):
            return False

    def report(self) -> pd.DataFrame:
        rows = []
        for name, e in store().items():
            w = e.get("Weight") or []
            if not w:
                continue
            i = max(range(len(w)), key=lambda k: w[k])
            _, ok = confident(e)
            rows.append(dict(Control=name, Usually=e["Value"][i], Share=w[i] / sum(w), Seen=e.get("N", 0),
                             Applied="not learned" if not self.watchable(name) else ("yes" if ok else "not yet")))
        T = pd.DataFrame(rows, columns=["Control", "Usually", "Share", "Seen", "Applied"])
        return T.sort_values("Share", ascending=False, kind="mergesort").reset_index(drop=True)

    def forget(self) -> None:
        prefs.set(PREF, {})

    def set_learning(self, tf: bool) -> None:
        self.learning = bool(tf)
        prefs.set("Learn", self.learning)
