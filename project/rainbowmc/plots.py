"""扁球研究的静态制图输出。"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save(figure, output, name):
    figure.savefig(output / f"{name}.png", dpi=180)
    figure.savefig(output / f"{name}.svg")
    plt.close(figure)
