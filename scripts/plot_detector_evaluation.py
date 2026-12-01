"""Plot accuracy and timing together from completed comparison artifacts."""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def metrics(path):
    result = defaultdict(dict)
    with path.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            if row['value']:
                result[row['model']][row['group'], row['metric']] = float(row['value'])
    return result


def bars(target, title, series, names, ylabel, ceiling=None):
    fig, ax = plt.subplots(figsize=(9, 4.7), layout='constrained')
    x = np.arange(len(names))
    width = .8 / len(series)
    for i, (label, values) in enumerate(series.items()):
        ax.bar(x + (i-(len(series)-1)/2)*width, values, width, label=label)
    ax.set(xticks=x, xticklabels=names, ylabel=ylabel, title=title, ylim=(0, ceiling))
    ax.grid(axis='y', alpha=.2)
    ax.legend()
    fig.savefig(target, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('common', 'football', 'latency', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.output = args.output.resolve()
    common = metrics(args.common)
    football = metrics(args.football)
    latency = {r['model']: r for r in json.loads(args.latency.read_text())['summary']}
    models = list(common)
    title = 'Phase A shared validation'
    for name, data, selections, ylabel in (
        ('overall', common, [('mAP50', 'mAP50'), ('mAP50–95', 'mAP50-95'), ('Micro F1', 'micro_F1')], 'Score'),
        ('per_class_ap', football, [(label.title(), f'{label}_AP50-95')
                                   for label in ('ball', 'player', 'referee')], 'AP50–95'),
        ('ball_size', common, [(size, f'ball_recall_size{size}_c0.25_iou0.5')
                               for size in ('<8', '8-16', '>16')], 'Ball recall'),
    ):
        bars(args.output/f'{name}.png', title,
             {label: [row.get(('all', key), np.nan) for row in data.values()] for label, key in selections},
             list(data), ylabel, 1)
    bars(args.output/'ball_source.png', title,
         {source: [common[m][f'data_source={source}', 'ball_recall'] for m in models]
          for source in ('football', 'soccernet')}, models, 'Ball recall', 1)
    bars(args.output/'latency.png', 'RTX 5070 still-frame benchmark',
         {label: [latency[m][key] for m in models] for label, key in
          [('Median', 'median_ms'), ('p90', 'p90_ms')]}, models, 'End-to-end latency (ms)')
    fig, ax = plt.subplots(figsize=(8, 4.7), layout='constrained')
    for model in models:
        x, y = latency[model]['median_ms'], common[model]['all', 'ball_AP50-95']
        ax.scatter(x, y, label=model)
    ax.set(xlabel='Median end-to-end latency (ms)', ylabel='Ball AP50–95',
           title='Phase A accuracy and RTX 5070 latency')
    ax.grid(alpha=.2)
    ax.legend()
    fig.savefig(args.output/'accuracy_latency.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
