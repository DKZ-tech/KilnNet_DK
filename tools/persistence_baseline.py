# -*- coding: utf-8 -*-
'''persistence_baseline.py -- 两个零参数基线：持续不变、均值漂移。

口径与 evaluate_kiln.py 一致：只统计 node_type==0 的内部节点，从测试集第 0 帧出发外推 n 步，
与真值逐步比较。键名取自 dataset/kiln.py：temperature (T,N)、node_type (N,)。
均值漂移给出两个版本：训练集均值（可复现，不含测试信息）与测试段均值（事后信息，仅作对照）。

用法：python -I tools/persistence_baseline.py --data data/datapkls --steps 100
'''
import argparse
import os

import h5py
import numpy as np


def load(path):
    with h5py.File(path, 'r') as f:
        return np.asarray(f['temperature']), np.asarray(f['node_type']).reshape(-1)


def rmse_curve(T, m, drift, n):
    return [float(np.sqrt(np.mean((T[0, m] + k * drift - T[k, m]) ** 2))) for k in range(1, n + 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/datapkls')
    ap.add_argument('--steps', type=int, default=100)
    a = ap.parse_args()

    Ttr, nt = load(os.path.join(a.data, 'train.h5'))
    Tte, _ = load(os.path.join(a.data, 'test.h5'))
    m = (nt == 0)
    n = min(a.steps, Tte.shape[0] - 1)
    d_train = float(np.diff(Ttr[:, m], axis=0).mean())
    d_test = float(np.diff(Tte[:, m], axis=0).mean())

    rows = [('persistence (zero drift)', 0.0),
            ('mean drift, train mean %.4f K/step' % d_train, d_train),
            ('mean drift, test mean %.4f K/step (post-hoc)' % d_test, d_test)]
    print('frames', Tte.shape[0], 'interior', int(m.sum()), 'steps', n)
    for name, d in rows:
        c = rmse_curve(Tte, m, d, n)
        print('%-46s step1=%.2f step10=%.2f step50=%.2f step%d=%.2f K' % (
            name, c[0], c[min(9, n - 1)], c[min(49, n - 1)], n, c[-1]))
    print('reference: A0 step100 = 103.92 K; B5 early group 21.4-21.5 K')


if __name__ == '__main__':
    main()
