import matplotlib.pyplot as plt


def plot_predictions(y_true, y_pred, output_path):
    """Scatter plot of predicted vs true MOS, with the y = x line, saved to output_path."""
    fig, ax = plt.subplots(figsize=(6, 6), dpi=300)

    ax.scatter(
        y_true, y_pred,
        s=28, alpha=0.6,
        facecolors='#3b6fa0', edgecolors='none',
    )

    lo = min(min(y_true), min(y_pred))
    hi = max(max(y_true), max(y_pred))
    margin = 0.05 * (hi - lo)
    lo, hi = lo - margin, hi + margin
    ax.plot([lo, hi], [lo, hi], linestyle='--', linewidth=1.2, color='#444444')

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel('True MOS', fontsize=12)
    ax.set_ylabel('Predicted MOS', fontsize=12)
    ax.tick_params(labelsize=10)
    ax.set_aspect('equal', adjustable='box')

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, linestyle=':', linewidth=0.5, alpha=0.5)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
