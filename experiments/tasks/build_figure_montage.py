from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from utils.experiment_utils import ROOT


def main():
    figure_dir = ROOT / 'figures_final'
    images = sorted(figure_dir.glob('fig*.png'))
    images = [path for path in images if path.name != 'montage.png']
    if len(images) < 10:
        raise RuntimeError(f'expected at least ten figures, found {len(images)}')
    images = images[:10]
    figure, axes = plt.subplots(5, 2, figsize=(14, 22), constrained_layout=True)
    for axis, path in zip(axes.ravel(), images):
        axis.imshow(mpimg.imread(path))
        axis.set_title(path.stem.replace('_', ' '), fontsize=10)
        axis.axis('off')
    figure.savefig(figure_dir / 'montage.png', dpi=160, bbox_inches='tight')
    plt.close(figure)
    print({'montage_panels': len(images)})


if __name__ == '__main__':
    main()
