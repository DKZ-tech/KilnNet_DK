#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
08_build_batch_journal.py
=========================
基于用户录制的 DK_journal_1（GUI 命令模板），生成批量导出 journal。

策略：
  - 复用录制 journal 中的 GUI 命令（cx-gui-do ...），这些命令已经过验证
  - 每帧流程：读入 dat.h5 → 重建 plane-zx 截面 → 导出 EnSight
  - 从 3.80 开始，每 0.2 递增，到 103.60（已删除损坏的 103.80~106.00）
  - 跳过已导出的 0.20~3.60

用法：
  python 08_build_batch_journal.py [--start 3.80] [--end 103.60]
  生成 fluent_case/batch_export.jou
"""

import os
import re
import argparse

# 从录制 journal 提取的导出命令模板（含文件名占位符 __NAME__）
# 注意：plane-zx 需要先创建（Plane Surface Y=0），再导出
EXPORT_TEMPLATE = '''(cx-gui-do cx-set-list-tree-selections "NavigationPane*Frame2*Table1*List_Tree2" (list "Results|Surfaces|plane-zx"))
(cx-gui-do cx-set-list-tree-selections "NavigationPane*Frame2*Table1*List_Tree2" (list "Results|Surfaces|plane-zx"))
(cx-gui-do cx-activate-item "NavigationPane*Frame2*Table1*List_Tree2")
(cx-gui-do cx-set-list-tree-selections "NavigationPane*Frame2*Table1*List_Tree2" (list "Results|Surfaces|plane-zx"))
(cx-gui-do cx-set-real-entry-list "Plane Surface*Table1*Frame3*Table1*Table1(Point)*RealEntry2(Y)" '( 0))
(cx-gui-do cx-activate-item "Plane Surface*Table1*Frame3*Table1*Table1(Point)*RealEntry2(Y)")
(cx-gui-do cx-activate-item "Plane Surface*PanelButtons*PushButton1(OK)")
(cx-gui-do cx-activate-item "Plane Surface*PanelButtons*PushButton1(OK)")
(cx-gui-do cx-activate-item "Plane Surface*PanelButtons*PushButton2(Cancel)")
(cx-gui-do cx-activate-item "MenuBar*ExportSubMenu*Solution Data...")
(cx-gui-do cx-set-list-selections "Export*Table1*Table1*DropDownList2(File Type)" '( 5))
(cx-gui-do cx-activate-item "Export*Table1*Table1*DropDownList2(File Type)")
(cx-gui-do cx-set-toggle-button2 "Export*Table1*Table2*Table1*ToggleBox4(Location)*Cell Center" #t)
(cx-gui-do cx-activate-item "Export*Table1*Table2*Table1*ToggleBox4(Location)*Cell Center")
(cx-gui-do cx-set-toggle-button2 "Export*Table1*Table2*Table1*ToggleBox5(Format)*ASCII" #t)
(cx-gui-do cx-activate-item "Export*Table1*Table2*Table1*ToggleBox5(Format)*ASCII")
(cx-gui-do cx-set-toggle-button2 "Export*Table1*Table2*Table1*ToggleBox10*CheckButton1(EnSight Parallel)" #t)
(cx-gui-do cx-activate-item "Export*Table1*Table2*Table1*ToggleBox10*CheckButton1(EnSight Parallel)")
(cx-gui-do cx-activate-item "Export*Table1*Table2*Table2*List1(Cell Zones)")
(cx-gui-do cx-set-list-selections "Export*Table1*Table2*Table2*List1(Cell Zones)" '())
(cx-gui-do cx-activate-item "Export*Table1*Table2*Table2*List1(Cell Zones)")
(cx-gui-do cx-set-list-selections "Export*Table1*Table2*Table3*List1(Surfaces)" '( 7))
(cx-gui-do cx-activate-item "Export*Table1*Table2*Table3*List1(Surfaces)")
(cx-gui-do cx-set-list-selections "Export*Table1*Table2*Table4*List1(Quantities)" '( 0))
(cx-gui-do cx-activate-item "Export*Table1*Table2*Table4*List1(Quantities)")
(cx-gui-do cx-set-list-selections "Export*Table1*Table2*Table4*List1(Quantities)" '( 0 9))
(cx-gui-do cx-activate-item "Export*Table1*Table2*Table4*List1(Quantities)")
(cx-gui-do cx-set-list-selections "Export*Table1*Table2*Table4*List1(Quantities)" '( 0 9 11))
(cx-gui-do cx-activate-item "Export*Table1*Table2*Table4*List1(Quantities)")
(cx-gui-do cx-set-list-selections "Export*Table1*Table2*Table4*List1(Quantities)" '( 0 9 11 35))
(cx-gui-do cx-activate-item "Export*Table1*Table2*Table4*List1(Quantities)")
(cx-gui-do cx-activate-item "Export*PanelButtons*PushButton1(OK)")
(cx-gui-do cx-set-file-dialog-entries "Select File" '( "__NAME__") "EnSight Case Gold Files ()")'''

# 读入 dat 的命令模板（GUI 方式，能自动触发 HDF5 加载）
READ_DATA_TEMPLATE = '''(cx-gui-do cx-activate-item "MenuBar*ReadSubMenu*Data...")
(cx-gui-do cx-set-file-dialog-entries "Select File" '( "__DAT__") "All Data Files (*.dat*)")'''


def find_exported(fluent_dir):
    """返回已导出帧的时间步集合。"""
    exported = set()
    for name in os.listdir(fluent_dir):
        m = re.match(r'CASE1_TRANS-1-(\d+\.\d+)$', name)
        if m and os.path.isdir(os.path.join(fluent_dir, name)):
            exported.add(float(m.group(1)))
    return exported


def main():
    parser = argparse.ArgumentParser(description='生成批量导出 journal')
    parser.add_argument('--start', type=float, default=3.80)
    parser.add_argument('--end', type=float, default=103.60)
    parser.add_argument('--dir', default=None)
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    fluent_dir = (args.dir or os.path.join(project_root, 'fluent_case')).replace('\\', '/')

    exported = find_exported(fluent_dir)
    print(f"已导出帧数: {len(exported)}")

    # 生成待处理时间步列表
    steps = []
    t = args.start
    while t <= args.end + 1e-9:
        steps.append(round(t, 2))
        t = round(t + 0.2, 2)

    # 过滤掉已导出的
    todo = [s for s in steps if s not in exported]
    print(f"时间步范围 {args.start}~{args.end}, 待导出 {len(todo)} 帧")
    if todo:
        print(f"  首帧 {todo[0]}, 末帧 {todo[-1]}")

    lines = []
    lines.append('; ================================================================')
    lines.append(';  批量导出 plane-zx 截面 EnSight Case Gold（自动生成）')
    lines.append(f';  共 {len(todo)} 帧, 从 {args.start} 到 {args.end}')
    lines.append(';  基于录制 journal DK_journal_1 的 GUI 命令模板')
    lines.append('; ================================================================')
    lines.append('')
    lines.append('/file/set-tui-version "23.1"')
    lines.append('')

    for s in todo:
        t_str = f'{s:.2f}'
        dat_name = f'case1_trans-1-{t_str}.dat.h5'
        ens_name = f'CASE1_TRANS-1-{t_str}'

        lines.append(f'; ==================== t = {t_str} ====================')
        # 读入数据
        lines.append(READ_DATA_TEMPLATE.replace('__DAT__', dat_name))
        # 导出
        lines.append(EXPORT_TEMPLATE.replace('__NAME__', ens_name))
        lines.append('')

    out = os.path.join(fluent_dir, 'batch_export.jou').replace('\\', '/')
    with open(out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    print(f"\nJournal 已生成: {out}")
    print(f"共 {len(todo)} 帧命令")
    print()
    print("在 Fluent 执行:")
    print(f'  file/read-journal "{out}"')
    print()
    print("注意:")
    print("  1. 执行前请先确认 case 已读入（case1_trans-1.cas.h5）")
    print("  2. 建议先试跑 1 帧验证，再全量执行")


if __name__ == '__main__':
    main()
