import matplotlib.pyplot as plt

def get_edges(n):
    '''
    left-top corner is (0, 0)
    The plaquette is made of two side rectangles (2n * n) and one middle square (n*n) with boundary removed except for the top boundary.
    '''
    edges = []
    # left-top corner
    for r in range(3*n):
        for c in range(5*n):
            edge = ((r, c), 'H')
            edges.append(edge)
            edge = ((r, c), 'V')
            edges.append(edge)
    for r in range(3*n):
        edge = ((r, 5*n), 'V')
        edges.append(edge)
    for c in range(5*n):
        edge = ((3*n, c), 'H')
        edges.append(edge)
    for c in range(5*n):
        edges.remove(((0, c), 'H'))

    return edges

def define_B_and_C(n):
    all_edges = set(get_edges(n))
    setC = set()
    for r in range(2*n):
        for c in range(n, 4*n):
            setC.add(((r, c), 'H'))
            setC.add(((r, c), 'V'))
    for r in range(2*n):
        setC.add(((r, 4*n), 'V'))
    for c in range(3*n):
        setC.add(((2*n, n+c), 'H'))

    setB = set()
    # Extending the grid distance by n steps.
    for r in range(n):
        for c in range(2*n, 3*n):
            setB.add(((r, c), 'H'))
            setB.add(((r, c), 'V'))
    for r in range(n):
        setB.add(((r, 3*n), 'V'))
    for c in range(n):
        setB.add(((n, 2*n+c), 'H'))
    setC = setC - setB
    setA = all_edges - setB - setC

    return setA, setB, setC


def plot_regions(n):
    """
    Plot the lattice showing regions A, B, and C in different colors.
    Region A: edges in A (blue)
    Region B: edges in B (red)
    Region C: edges in C (green)
    """

    allEdges = set(get_edges(n))
    setA, setB, setC = define_B_and_C(n)
    setA = setA.intersection(allEdges)
    setB = setB.intersection(allEdges)
    setC = setC.intersection(allEdges)
    bdy = []
    for i in range(n+2):
        bdy.append(((0, n - 1 + i), 'H'))
    bdy.append(((0, n - 1), 'V'))
    bdy.append(((0, 2*n +  1), 'V'))
    for i in range(n - 1):
        bdy.append(((n - 1 - i, i), 'H'))
        bdy.append(((n - 1 - i, i), 'V'))
        bdy.append(((n - 1 - i, 3 * n - 1 - i), 'H'))
        bdy.append(((n - 1 - i, 3 * n - i), 'V'))
    plt.figure(figsize=(7, 7))

    # Plot all edges in A (blue)
    for edge in setA:
        (r, c), typ = edge
        if typ == 'H':
            x1, y1 = c, r
            x2, y2 = c + 1, r
        else:
            x1, y1 = c, r
            x2, y2 = c, r + 1
        plt.plot([x1, x2], [y1, y2], color='blue', lw=2, alpha=0.5)

    # Plot all edges in B (red)
    for edge in setB:
        (r, c), typ = edge
        if typ == 'H':
            x1, y1 = c, r
            x2, y2 = c + 1, r
        else:
            x1, y1 = c, r
            x2, y2 = c, r + 1
        plt.plot([x1, x2], [y1, y2], color='red', lw=2, alpha=0.5)

    # Plot all edges in C (green)
    for edge in setC:
        (r, c), typ = edge
        if typ == 'H':
            x1, y1 = c, r
            x2, y2 = c + 1, r
        else:
            x1, y1 = c, r
            x2, y2 = c, r + 1
        plt.plot([x1, x2], [y1, y2], color='green', lw=2, alpha=0.5)

    # Add a legend manually.
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], color='blue', lw=2, label='Region A'),
                       Line2D([0], [0], color='red', lw=2, label='Region C'),
                       Line2D([0], [0], color='green', lw=2, label='Region B')]
    plt.legend(handles=legend_elements, loc='upper right')

    plt.title("Regions A (blue), B (red), C (green)")
    plt.xlim(-0.5, n + 0.5)
    plt.ylim(-0.5, n + 0.5)
    plt.gca().invert_yaxis()
    plt.axis('equal')
    plt.axis('off')
    plt.show()
    print("setA:", setA)
    print("setB:", setB)
    print("setC:", setC)
    return setA, setB, setC
