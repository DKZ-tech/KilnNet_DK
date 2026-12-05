# -*- coding: utf-8 -*-
"""
plot_source_learnability.py —— 源项可学性对比图（论文 Fig 3a）
================================================================
把 probe_source_learnability.py 输出的 R² 数字画成柱状图，展示核心论点：
  线性/二次模型 R² ≈ 0（源项不是状态特征的低阶函数）
  vs 气候态 R² = 0.9074（作为空间先验高度可学）。

数据（probe_source_learnability.py 实测，data/datapkls，60 帧 train / 20 帧 valid）：
  线性（6 特征）      valid R² = 0.0032
  二次多项式（12 特征）valid R² = 0.0049
  气候态（空间先验）   valid R² = 0.9074

用法：
  python plot_source_learnability.py --out result/source_term_learnability.png
"""
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='result/source_term_learnability.png')
    args = ap.parse_args()

    models = ['Linear\n(6 features)', 'Quadratic\n(12 features)',
              'Climatological\n(spatial prior)']
    r2 = [0.0032, 0.0049, 0.9074]
    colors = ['#9AA0A6', '#9AA0A6', '#0055D4']

    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    bars = ax.bar(models, r2, color=colors, width=0.55, edgecolor='none')

    # 参考线：y=0（R² 基准）与 y=0.9074（气候态上限）
    ax.axhline(0, color='black', linewidth=0.8)
    ax.axhline(0.9074, color='#0055D4', linewidth=0.8, linestyle='--', alpha=0.35)

    # 柱顶标数值
    for b, v in zip(bars, r2):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f'{v:.3f}',
                ha='center', va='bottom', fontsize=9)

    # 强调气候态
    ax.annotate('highly learnable\nas a spatial prior',
                xy=(2, 0.9074), xytext=(1.12, 0.62),
                arrowprops=dict(arrowstyle='->', color='#0055D4', lw=1.2),
                fontsize=8.5, color='#0055D4', ha='center')

    ax.set_ylabel('Validation $R^2$', fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(range(3))
    ax.set_xticklabels(models, fontsize=8.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(labelsize=8.5)

    plt.tight_layout()
    plt.savefig(args.out, dpi=300, bbox_inches='tight')
    print(f'图已保存: {args.out}')


if __name__ == '__main__':
    main()
