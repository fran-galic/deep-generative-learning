import matplotlib.pyplot as plt


def weight_grid(weights, shape, title, filename, absolute=False, limit=None):
    images = weights.T.reshape(-1, *shape)
    if limit is None:
        limit = images.abs().max().item()
    fig, axes = plt.subplots(10, 10, figsize=(9, 9), layout="constrained")
    for ax, image in zip(axes.flat, images):
        plot = ax.imshow(image, cmap="magma" if absolute else "RdBu_r",
                         vmin=0 if absolute else -limit, vmax=limit,
                         interpolation="nearest")
        ax.axis("off")
    fig.colorbar(plot, ax=axes, shrink=0.65)
    fig.suptitle(title)
    fig.savefig(filename, dpi=150)
    plt.show()


def digit_grid(rows, title, filename):
    count = len(next(iter(rows.values())))
    fig, axes = plt.subplots(len(rows), count, figsize=(12, 1.15 * len(rows)),
                             squeeze=False, layout="constrained")
    for row, (label, images) in zip(axes, rows.items()):
        for ax, image in zip(row, images):
            ax.imshow(image.reshape(28, 28), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        row[0].set_ylabel(label, rotation=0, ha="right", va="center")
    fig.suptitle(title)
    fig.savefig(filename, dpi=150)
    plt.show()
