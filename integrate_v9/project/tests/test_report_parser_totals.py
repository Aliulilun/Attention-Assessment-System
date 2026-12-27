# -*- coding: utf-8 -*-
"""總分 = 各關得分加總；報告檔的 Total Score 其實是「有注視事件的關卡數」。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ui"))

from report_parser import parse_report

REPORT = """=== Result Summary ===
Video: c:\project\hurry\video\42.mp4
Total Score: 2
Total Gazing Events: 5
01. Stage 1 -- 真人指近物(Pointing - Near) -- 反應等級 LI(3分)
    T0       = 5.83s
02. Stage 2 -- 真人指近物(Pointing - Near) -- 反應等級 HI(4分)
    T0       = 9.00s
03. Stage 3 -- 真人指遠物(Pointing - Far)
    T0       = 未偵測
11. Stage 11 -- 機指近物(Pointing - Near) -- 反應等級 LR(1分)
    T0       = 300.00s
"""


def _parse(tmp_path, max_stage=10):
    path = tmp_path / "42.txt"
    path.write_text(REPORT, encoding="utf-8")
    return parse_report(path, max_stage=max_stage)


def test_total_score_is_sum_of_stage_totals(tmp_path):
    assert _parse(tmp_path)["total_score"] == 7


def test_gazed_stages_keeps_report_header_value(tmp_path):
    assert _parse(tmp_path)["gazed_stages"] == 2


def test_total_score_ignores_stages_beyond_max_stage(tmp_path):
    assert _parse(tmp_path, max_stage=14)["total_score"] == 8


def test_missing_stage_totals_count_as_zero(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("=== Result Summary ===\nTotal Score: 0\n", encoding="utf-8")
    report = parse_report(path)
    assert report["total_score"] == 0
    assert report["gazed_stages"] == 0
