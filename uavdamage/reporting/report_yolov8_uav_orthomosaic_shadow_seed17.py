"""Paired five-fold shadow report with fixed epoch/threshold and a provisional decision."""
import sys

from uavdamage.experiments.yolo.orthomosaic import yolov8_uav_orthomosaic_shadow_runtime as rt
from uavdamage.reporting.orthomosaic_report import PilotReport

ROOT, OUTPUT = rt.ROOT, rt.OUTPUT
report = PilotReport(sys.modules[__name__])
selected_comparison = report.selected_comparison
visual_evidence = report.visual_evidence
aggregate = report.aggregate
record_completion = report.record_completion
