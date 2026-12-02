import matplotlib.pyplot as plt


def plot_predictions(y_true, y_pred, output_path):
    """Scatter plot of predicted vs true MOS, saved to output_path."""
    fig, ax = plt.subplots(figsize=(6, 6), dpi=300)

    ax.scatter(
        y_true, y_pred,
        s=28, alpha=0.6,
        facecolors='#3b6fa0', edgecolors='none',
    )

    ax.set_xlabel('True MOS', fontsize=12)
    ax.set_ylabel('Predicted MOS', fontsize=12)
    ax.tick_params(labelsize=10)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.5)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
