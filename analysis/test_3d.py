import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

vertices = np.array([
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.5, np.sqrt(3) / 2, 0.0],
    [0.5, np.sqrt(3) / 6, np.sqrt(2 / 3)],
])
faces = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]

fig = plt.figure(figsize=(11, 10))
ax = fig.add_subplot(111, projection='3d')

triangles = [vertices[list(face)] for face in faces]
tetra = Poly3DCollection(
    triangles,
    facecolors='#a8dadc',
    edgecolors='#1d3557',
    linewidths=1.8,
    alpha=0.15,
    zorder=1
)
ax.add_collection3d(tetra)

for start, end in edges:
    segment = vertices[[start, end]]
    ax.plot(segment[:, 0], segment[:, 1], segment[:, 2], color='#1d3557', linewidth=2.2, zorder=2)

centroid = vertices.mean(axis=0)
minimal_state = vertices[3]

for vertex in vertices:
    guide = np.vstack([centroid, vertex])
    ax.plot(
        guide[:, 0],
        guide[:, 1],
        guide[:, 2],
        color='#e63946',
        linewidth=1.6,
        linestyle='--',
        alpha=1.0,
        zorder=10
    )

ax.scatter(*centroid, s=620, color='#e63946', alpha=0.2, edgecolors='none', depthshade=False, zorder=11)
ax.scatter(*centroid, s=360, color='#e63946', alpha=0.2, edgecolors='none', depthshade=False, zorder=12)
ax.scatter(*centroid, s=210, color='#e63946', edgecolors='white', linewidths=2.0, depthshade=False, zorder=13)
ax.scatter(*minimal_state, s=260, color='#ffb703', edgecolors='white', linewidths=2.0, depthshade=False, zorder=14)

mins = vertices.min(axis=0) - 0.18
maxs = vertices.max(axis=0) + 0.18
ax.set_xlim(mins[0], maxs[0])
ax.set_ylim(mins[1], maxs[1])
ax.set_zlim(mins[2], maxs[2])
ax.set_box_aspect(maxs - mins)
ax.set_axis_off()
ax.view_init(elev=30, azim=-60)
plt.savefig("test_plot2.png")
