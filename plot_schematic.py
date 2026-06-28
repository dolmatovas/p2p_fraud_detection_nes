import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

# Генерируем граф с двумя чёткими сообществами
# Первое сообщество — фрод (20 узлов), второе — легитимные (20 узлов)
from networkx.generators.community import random_partition_graph

sizes = [20, 20]       # два сообщества по 20 узлов
p_in = 0.4             # высокая вероятность связей внутри сообщества
p_out = 0.02           # очень низкая вероятность связей между сообществами
G = random_partition_graph(sizes, p_in, p_out, seed=42)

# Присваиваем метки групп
for node in G.nodes():
    if node < 20:
        G.nodes[node]['group'] = 'fraud'
    else:
        G.nodes[node]['group'] = 'legit'

# Цвета узлов
colors = ['red' if G.nodes[n]['group'] == 'fraud' else 'lightblue' for n in G.nodes()]

# Размер узлов (немного разные для наглядности)
sizes = [60 if G.nodes[n]['group'] == 'fraud' else 40 for n in G.nodes()]

# Рисуем
plt.figure(figsize=(10, 8))
pos = nx.spring_layout(G, seed=42, k=0.3, iterations=50)

# Рисуем узлы
nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=sizes, alpha=0.8)
# Рисуем рёбра (серые, полупрозрачные)
nx.draw_networkx_edges(G, pos, edge_color='gray', alpha=0.3, width=0.8)

# Легенда
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='red', label='Фродовые аккаунты (кластер)'),
    Patch(facecolor='lightblue', label='Легитимные аккаунты'),
]
plt.legend(handles=legend_elements, loc='upper right', fontsize=12)

plt.title('Схематичное представление графа транзакций\n(фродовые аккаунты образуют плотный кластер)', fontsize=14)
plt.axis('off')
plt.tight_layout()

# Сохраняем
import os
from src.config import ASSETS_DIR
os.makedirs(ASSETS_DIR, exist_ok=True)
save_path = os.path.join(ASSETS_DIR, 'schematic_graph.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Схематичный граф сохранён: {save_path}")
plt.close()