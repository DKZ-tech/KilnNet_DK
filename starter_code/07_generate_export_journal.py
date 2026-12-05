#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
07_generate_export_journal.py
=============================
生成 Fluent Journal 脚本，用官方 transient-export 命令批量导出
回转窑 plane-zx 截面所有时间步的 EnSight Case Gold 数据。

关键背景：
  530 个 case1_trans-1-<t>.dat.h5 中，518 个合法（0.20~103.60），
  12 个损坏（103.80~106.00，文件头全零）。
  Fluent 提供专门命令 /file/transient-export/ensight-gold-from-existing-files
  可一次性读入 cas + 多个 dat 批量转 EnSight，无需手动逐帧循环。

用法：
  python 07_generate_export_journal.py [--test]

  --test  只生成第 1 帧的验证版 journal，先验证命令可用
  不加参数则生成完整 journal

生成后在 Fluent 控制台执行：
  file/read-journal "D:/Github_projects/meshGraphNets_pytorch/fluent_case/batch_export_ensight.jou"
"""

import os
import re
import argparse


def find_dat_files(fluent_dir):
    good, bad = [], []
    for f in sorted(os.listdir(fluent_dir)):
        if not f.endswith('.dat.h5'):
            continue
        path = os.path.join(fluent_dir, f)
        with open(path, 'rb') as fh:
            head = fh.read(8)
        if head[:8] == b'\x89HDF\r\n\x1a\n':
            good.append(f)
        else:
            bad.append(f)
    return good, bad


def main():
    parser = argparse.ArgumentParser(description='生成批量导出 Journal')
    parser.add_argument('--test', action='store_true',
                        help='只生成第 1 帧验证版 journal')
    parser.add_argument('--dir', '-d', default=None)
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    fluent_dir = (args.dir or os.path.join(project_root, 'fluent_case')).replace('\\', '/')

    good, bad = find_dat_files(fluent_dir)
    print(f"合法 dat.h5: {len(good)} 个, 损坏: {len(bad)} 个")

    # 只保留合法的，按时间步排序
    files = sorted(good, key=lambda x: float(re.search(r'-(\d+\.\d+)\.dat', x).group(1)))

    if args.test:
        files = files[:1]
        print("验证模式：只导出第 1 帧")

    baseline = fluent_dir
    # case 文件名（不带扩展名，供命令用）
    cas_base = 'case1_trans-1'  # case1_trans-1.cas.h5 的基准名

    lines = []
    lines.append('; ================================================================')
    lines.append(';  批量导出 plane-zx EnSight Case Gold（官方 transient-export 命令）')
    lines.append(';  帧数: %d' % len(files))
    lines.append('; ================================================================')
    lines.append('')
    lines.append('; 读入 case（HDF5）')
    lines.append(f'/file/read-case "{fluent_dir}/{cas_base}.cas.h5"')
    lines.append('')
    lines.append('; 逐帧读 data 并导出 EnSight（因为 transient-export 命令对 HDF5')
    lines.append('; 现有文件的兼容性不确定，采用最稳妥的逐帧 read-data + export 方式）')
    lines.append('')

    for f in files:
        t = re.search(r'-(\d+\.\d+)\.dat', f).group(1)
        t_str = f'{float(t):.2f}'
        ens_path = f'{fluent_dir}/CASE1_TRANS-1-{t_str}'
        lines.append(f'; ---- t = {t_str} ----')
        lines.append(f'/file/read-data "{fluent_dir}/{f}"')
        # export: 文件名(不含扩展) 后跟 surface 和变量
        lines.append(f'/file/export/ensight-case-gold "{ens_path}" () () "plane-zx" () '
                     f'pressure x_velocity z_velocity temperature velocity q')
        lines.append('')

    lines.append('(display "批量导出完成")')
    lines.append('')

    out = os.path.join(fluent_dir, 'batch_export_ensight.jou').replace('\\', '/')
    with open(out, 'w', encoding='utf-8') as fw:
        fw.write('\n'.join(lines))
    print(f"\nJournal 已生成: {out}")
    print("在 Fluent 执行: file/read-journal \"%s\"" % out)


if __name__ == '__main__':
    main()
