# viz.py
import matplotlib.pyplot as plt
import numpy as np

def radar_plot(categories, values, out_file='radar.png'):
    N = len(categories)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    values = list(values)
    values += values[:1]
    angles += angles[:1]
    fig, ax = plt.subplots(subplot_kw={'polar':True})
    ax.plot(angles, values)
    ax.fill(angles, values, alpha=0.25)
    ax.set_thetagrids(np.degrees(angles[:-1]), categories)
    plt.tight_layout()
    fig.savefig(out_file)
    plt.close(fig)
    return out_file
