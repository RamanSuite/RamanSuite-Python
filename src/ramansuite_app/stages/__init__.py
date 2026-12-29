"""The seven stages of the pipeline."""

from .correct import CorrectStage
from .data import DataStage
from .figures import FiguresStage
from .fit import FitStage
from .peaks import PeaksStage
from .physics import PhysicsStage
from .report import ReportStage


def make_stages(app) -> dict:
    return dict(data=DataStage(app), correct=CorrectStage(app), fit=FitStage(app),
                peaks=PeaksStage(app), physics=PhysicsStage(app), figures=FiguresStage(app),
                report=ReportStage(app))
