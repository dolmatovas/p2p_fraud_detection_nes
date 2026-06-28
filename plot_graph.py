import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import random

from config import DATA_DIR, ASSETS_DIR
from graph_features import build_transaction_graph

# 1. Загрузка данных
accounts = pd.read_csv(os.path.join(DATA_DIR, 'accounts.csv'))
transactions = pd.read_csv(os.path.join(DATA_DIR, 'transactions.csv'))

# 2. Строим граф
print("Строим граф...")
G = build_transaction_graph(transactions, accounts)
print(f"Всего узлов: {G.number_of_nodes()}, рёбер: {G.number_of_edges()}")

# 3. Находим фродовые аккаунты, которые есть в графе
fraud_accounts = set(accounts[accounts['is_fraud_account']]['account_id'])
fraud_in_graph = list(set(G.nodes()) & fraud_accounts)
print(f"Фродовых аккаунтов в графе: {len(fraud_in_graph)}")

# 4. Выбираем фродовый узел с наибольшей степенью (самый "активный" в кластере)
#    Если у него много связей, BFS захватит много соседей-фродов.
best_node = None
max_deg = -1
for node in fraud_in_graph:
    deg = G.degree(node)
    if deg > max_deg:
        max_deg = deg
        best_node = node

if best_node is None:
    print("Не найден фродовый узел в графе! Использую случайный.")
    best_node = random.choice(list(G.nodes()))

print(f"Стартовый фрод-узел: {best_node} (степень: {G.degree(best_node)})")

# 5. BFS от этого фродового узла, чтобы захватить кластер
#    depth_limit = 3 обычно хватает, чтобы охватить дропов и жертв
bfs_nodes = list(nx.bfs_tree(G, best_node, depth_limit=3).nodes())

# Если захватили слишком мало, увеличиваем глубину
if len(bfs_nodes) < 30:
    bfs_nodes = list(nx.bfs_tree(G, best_node, depth_limit=5).nodes())

# Ограничиваем количество, чтобы граф не был перегружен (макс 300 узлов)
if len(bfs_nodes) > 300:
    # Оставляем стартовый узел и его ближайших соседей (первые 300)
    # BFS выдает узлы в порядке удаления, первые самые близкие
    bfs_nodes = bfs_nodes[:300]

subG = G.subgraph(bfs_nodes)
print(f"Узлов в подграфе: {subG.number_of_nodes()}")
print(f"Рёбер в подграфе: {subG.number_of_edges()}")

# Считаем, сколько фрода в этом подграфе
fraud_in_subgraph = [n for n in subG.nodes() if n in fraud_accounts]
print(f"Фродовых узлов в подграфе: {len(fraud_in_subgraph)}")

# Если в подграфе меньше 3 фродовых узлов, пробуем найти другой узел
if len(fraud_in_subgraph) < 3:
    print("Мало фрода в подграфе, пробуем другой фрод-узел...")
    for node in fraud_in_graph[:20]:  # пробуем первые 20
        test_nodes = list(nx.bfs_tree(G, node, depth_limit=3).nodes())[:300]
        test_subG = G.subgraph(test_nodes)
        f_count = sum(1 for n in test_subG.nodes() if n in fraud_accounts)
        if f_count > len(fraud_in_subgraph):
            subG = test_subG
            fraud_in_subgraph = [n for n in subG.nodes() if n in fraud_accounts]
            if len(fraud_in_subgraph) >= 5:
                break

print(f"Итог: фродовых в подграфе: {len(fraud_in_subgraph)}")

# 6. Цвета узлов
node_colors = ['red' if n in fraud_accounts else 'lightblue' for n in subG.nodes()]


# 7. Рисуем граф с мелкими точками и большим количеством узлов
plt.figure(figsize=(14, 12))  # побольше холст
pos = nx.kamada_kawai_layout(subG)

# Узлы: размер 5 — почти как пиксели
nx.draw_networkx_nodes(subG, pos, node_color=node_colors, node_size=6, alpha=0.7)

# Рёбра: едва заметные, серые
nx.draw_networkx_edges(subG, pos, edge_color='gray', alpha=0.3, arrows=False, width=0.5)

# Легенда
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='red', label='Фродовый аккаунт'),
    Patch(facecolor='lightblue', label='Легитимный аккаунт'),
]
plt.legend(handles=legend_elements, loc='upper right', fontsize=12)

plt.title(f'Фрагмент графа вокруг фрод-кластера\n(красные – фродовые, {subG.number_of_nodes()} узлов, {subG.number_of_edges()} рёбер)', fontsize=14)
plt.axis('off')
plt.tight_layout()

# Сохраняем с высоким разрешением
os.makedirs(ASSETS_DIR, exist_ok=True)
save_path = os.path.join(ASSETS_DIR, 'graph_subset.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"Граф сохранён: {save_path}")
plt.close()