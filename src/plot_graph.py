import os
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

# Загружаем данные
from src.config import DATA_DIR, ASSETS_DIR
from src.graph_features import build_transaction_graph

# 1. Загрузка данных
accounts = pd.read_csv(os.path.join(DATA_DIR, 'accounts.csv'))
transactions = pd.read_csv(os.path.join(DATA_DIR, 'transactions.csv'))

# 2. Строим граф
print("Строим граф...")
G = build_transaction_graph(transactions, accounts)

# 3. Берём подграф из первых 150 узлов (или случайных)
#    Чтобы было наглядно и не слишком много
nodes = list(G.nodes())[:150]
subG = G.subgraph(nodes)

print(f"Узлов в подграфе: {subG.number_of_nodes()}")
print(f"Рёбер в подграфе: {subG.number_of_edges()}")

# 4. Определяем фродовые аккаунты
fraud_accounts = set(accounts[accounts['is_fraud_account']]['account_id'])

# Цвета для узлов
node_colors = []
for node in subG.nodes():
    if node in fraud_accounts:
        node_colors.append('red')
    else:
        node_colors.append('lightblue')

# 5. Рисуем граф
plt.figure(figsize=(12, 10))
pos = nx.spring_layout(subG, seed=42, k=0.5)  # k регулирует расстояние

# Рисуем узлы
nx.draw_networkx_nodes(subG, pos, node_color=node_colors, node_size=40, alpha=0.9)

# Рисуем рёбра
nx.draw_networkx_edges(subG, pos, edge_color='gray', alpha=0.5, arrows=False, width=1.0)

# Подписи узлов (можно отключить, если слишком много)
# nx.draw_networkx_labels(subG, pos, font_size=6, font_color='darkblue')

# Легенда
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='red', label='Фродовый аккаунт'),
    Patch(facecolor='lightblue', label='Легитимный аккаунт'),
]
plt.legend(handles=legend_elements, loc='upper right', fontsize=12)

plt.title('Фрагмент графа транзакций\n(красные – фродовые аккаунты)', fontsize=16)
plt.axis('off')
plt.tight_layout()

# Сохраняем
os.makedirs(ASSETS_DIR, exist_ok=True)
save_path = os.path.join(ASSETS_DIR, 'graph_subset.png')
plt.savefig(save_path, dpi=200, bbox_inches='tight')
print(f"Граф сохранён: {save_path}")

# Показать (если запускаете не в headless-режиме)
# plt.show()
plt.close()