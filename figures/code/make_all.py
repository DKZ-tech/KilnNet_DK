# -*- coding: utf-8 -*-
"""
make_all.py —— 一键生成论文全部插图（Fig.1 ~ Fig.7）
=====================================================
每张图有独立脚本（与本文件同目录），可单独运行：
    python Fig4_diagnostics.py

一次全出：
    python make_all.py
    python make_all.py fig2 fig4          # 只出指定几张

输出目录：上一级（docs/Pictures/paper_figures/），各图 PNG(300 dpi) + PDF。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import importlib                                                       # noqa: E402

FIGS = [
    ('fig1', 'Fig1_architecture'),
    ('fig3', 'Fig3_source_term'),
    ('fig4', 'Fig4_diagnostics'),
    ('fig5', 'Fig5_ablation'),
    ('fig6', 'Fig6_rollout_curves'),
    ('fig7', 'Fig7_prediction_vs_truth'),
]


def main(argv):
    wanted = {a.lower() for a in argv[1:]} or {k for k, _ in FIGS}
    for key, mod_name in FIGS:
        if key not in wanted:
            continue
        print(f'[{key}] {mod_name}')
        mod = importlib.import_module(mod_name)
        mod.main()
    print(f'\n全部图已写入: {os.path.dirname(HERE)}')


if __name__ == '__main__':
    main(sys.argv)
