import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d import proj3d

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
view_elev = 30
view_azim = -60

triangles = [vertices[list(face)] for face in faces]
tetra = Poly3DCollection(
    triangles,
    facecolors='#a8dadc',
    edgecolors='#1d3557',
    linewidths=1.8,
    alpha=0.15,
)
ax.add_collection3d(tetra)

for start, end in edges:
    segment = vertices[[start, end]]
    ax.plot(segment[:, 0], segment[:, 1], segment[:, 2], color='#1d3557', linewidth=2.2, zorder=4)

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
        alpha=0.8,
        zorder=5
    )

ax.scatter(*centroid, s=620, color='#e63946', alpha=0.2, edgecolors='none', depthshade=False, zorder=9)
ax.scatter(*centroid, s=360, color='#e63946', alpha=0.2, edgecolors='none', depthshade=False, zorder=10)
ax.scatter(*centroid, s=210, color='#e63946', edgecolors='white', linewidths=2.0, depthshade=False, zorder=11)
ax.scatter(*minimal_state, s=260, color='#ffb703', edgecolors='white', linewidths=2.0, depthshade=False, zorder=11)

ax.text2D(0.68, 0.35, 'Maximal entropy state', transform=ax.transAxes, fontsize=32, color='#b4232f')
ax.text2D(0.35, 0.85, 'Minimal entropy state', transform=ax.transAxes, fontsize=32, color='#c98200')

mins = vertices.min(axis=0) - 0.18
maxs = vertices.max(axis=0) + 0.18
ax.set_xlim(mins[0], maxs[0])
ax.set_ylim(mins[1], maxs[1])
ax.set_zlim(mins[2], maxs[2])
ax.set_box_aspect(maxs - mins)
ax.set_xticks([])
ax.set_yticks([])
ax.set_zticks([])
ax.set_axis_off()
ax.view_init(elev=view_elev, azim=view_azim)

for vertex in vertices:
    start_x, start_y, _ = proj3d.proj_transform(*centroid, ax.get_proj())
    end_x, end_y, _ = proj3d.proj_transform(*vertex, ax.get_proj())
    ax.add_line(Line2D(
        [start_x, end_x],
        [start_y, end_y],
        transform=ax.transData,
        color='#e63946',
        linewidth=1.8,
        linestyle='--',
        alpha=0.9,
        zorder=12,
    ))

ax.set_title('Entropy States on a Tetrahedron', fontsize=30, pad=20)

plt.tight_layout()
plt.savefig("test_plot.png")
