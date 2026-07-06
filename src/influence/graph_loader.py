import gzip
import random
import networkx as nx

def load_snap_graph(file_path: str) -> nx.DiGraph:
    """
    Loads a directed graph from a gzipped SNAP edgelist file.
    """
    G = nx.DiGraph()
    with gzip.open(file_path, 'rt', encoding='utf-8') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split()
            if len(parts) >= 2:
                u, v = int(parts[0]), int(parts[1])
                G.add_edge(u, v)
    return G

def extract_subgraph(G: nx.DiGraph, max_nodes: int, seed: int = None) -> nx.DiGraph:
    """
    Extracts a subgraph of size max_nodes from G using a randomized BFS traversal.
    This maintains community structure and connectivity much better than purely random node sampling.
    """
    if len(G) <= max_nodes:
        return G.copy()

    rng = random.Random(seed)
    selected_nodes = set()
    all_nodes = list(G.nodes())

    while len(selected_nodes) < max_nodes:
        # Pick a random starting node
        start_node = rng.choice(all_nodes)
        if start_node in selected_nodes:
            continue

        # BFS search
        queue = [start_node]
        visited = {start_node}

        while queue and len(selected_nodes) < max_nodes:
            curr = queue.pop(0)
            if curr not in selected_nodes:
                selected_nodes.add(curr)

            # Get neighbors (successors)
            neighbors = list(G.successors(curr))
            rng.shuffle(neighbors)
            for nbr in neighbors:
                if nbr not in visited and nbr not in selected_nodes:
                    visited.add(nbr)
                    queue.append(nbr)

    # Return the induced subgraph
    return G.subgraph(selected_nodes).copy()