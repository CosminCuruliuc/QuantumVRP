import networkx as nx
import matplotlib.pyplot as plt

G = nx.DiGraph()

nodes_v0 = {'d0': "d0\n(Start Depot)", 'df': "df\n(End Depot)"}
nodes_p = {'p1': "p1", 'p2': "p2"}
nodes_d = {'d1': "d1\n(livrare p1)", 'd2': "d2\n(livrare p2)"}

for node_id, label in nodes_v0.items():
    G.add_node(node_id, type='V0', label=label)
for node_id, label in nodes_p.items():
    G.add_node(node_id, type='P', label=label)
for node_id, label in nodes_d.items():
    G.add_node(node_id, type='D', label=label)

edges = [
    ('d0', 'p1'), ('p1', 'd1'),
    ('d1', 'p2'), ('p2', 'd2'),
    ('d2', 'df')
]
G.add_edges_from(edges)

pos = {
    'd0': (0, 2),
    'p1': (1.5, 3),
    'p2': (1.5, 1),
    'd1': (3, 3),
    'd2': (3, 1),
    'df': (4.5, 2)
}

node_labels = {node: G.nodes[node]['label'] for node in G.nodes()}

node_colors = []
node_shapes = []
node_sizes = []

for node in G.nodes():
    node_type = G.nodes[node]['type']
    if node_type == 'V0':
        node_colors.append('skyblue')
        node_shapes.append('o')
        node_sizes.append(3000)
    elif node_type == 'P':
        node_colors.append('lightgreen')
        node_shapes.append('s')
        node_sizes.append(2500)
    elif node_type == 'D':
        node_colors.append('lightcoral')
        node_shapes.append('o')
        node_sizes.append(2500)

plt.figure(figsize=(12, 7))

nodes_p_list = [node for node, data in G.nodes(data=True) if data['type'] == 'P']
nx.draw_networkx_nodes(G, pos,
                       nodelist=nodes_p_list,
                       node_color='lightgreen',
                       node_shape='s',
                       node_size=2500)

nodes_v0d_list = [node for node, data in G.nodes(data=True) if data['type'] == 'V0' or data['type'] == 'D']
colors_v0d = ['skyblue' if G.nodes[node]['type'] == 'V0' else 'lightcoral' for node in nodes_v0d_list]
sizes_v0d = [3000 if G.nodes[node]['type'] == 'V0' else 2500 for node in nodes_v0d_list]
nx.draw_networkx_nodes(G, pos,
                       nodelist=nodes_v0d_list,
                       node_color=colors_v0d,
                       node_shape='o',
                       node_size=sizes_v0d)

nx.draw_networkx_edges(G, pos,
                       edge_color='gray',
                       width=1.5,
                       arrows=True,
                       arrowstyle='-|>',
                       arrowsize=15,
                       connectionstyle='arc3,rad=0.1')

nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=9)

plt.title('Formalism VRPPD (G=(V,E), V = V0 U P U D)', fontsize=14)
plt.axis('off')
plt.tight_layout()

try:
    file_basename = 'VRPPD_NetworkX_Matplotlib'
    plt.savefig(f"{file_basename}.png", format="PNG")
    print(f"Graful a fost generat ca '{file_basename}.png'")
    plt.savefig(f"{file_basename}.pdf", format="PDF")
    print(f"Graful a fost generat ca '{file_basename}.pdf'")
except Exception as e:
    print(f"A apărut o eroare la generarea grafului cu NetworkX/Matplotlib: {e}")