"""
Графовая компонента: построение транзакционного графа и
извлечение графовых признаков.

Использует NetworkX для построения взвешенного ориентированного
графа, вычисляет PageRank, кластеризацию, центральности,
community detection и shortest-path до известных фродов.
"""

import numpy as np
import pandas as pd
import networkx as nx
from collections import defaultdict

import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

from config import GRAPH_LOOKBACK_DAYS, RANDOM_SEED


def build_transaction_graph(transactions: pd.DataFrame,
                            accounts: pd.DataFrame = None,
                            lookback_days: int = GRAPH_LOOKBACK_DAYS) -> nx.DiGraph:
    """
    Строит взвешенный ориентированный граф транзакций.
    
    Args:
        transactions: DataFrame с транзакциями
        accounts: DataFrame с аккаунтами (для доп. атрибутов узлов)
        lookback_days: сколько дней данных учитывать
        
    Returns:
        nx.DiGraph: взвешенный ориентированный граф
    """
    # Фильтруем по lookback
    if 'day_offset' in transactions.columns:
        tx_filtered = transactions[transactions['day_offset'] >= (transactions['day_offset'].max() - lookback_days)]
    else:
        tx_filtered = transactions
    
    G = nx.DiGraph()
    
    # Добавляем узлы
    all_senders = set(tx_filtered['sender_id'].unique())
    all_recipients = set(tx_filtered['recipient_id'].unique())
    all_accounts = all_senders | all_recipients
    
    for acc in all_accounts:
        G.add_node(acc)
    
    # Добавляем атрибуты аккаунтов, если есть
    if accounts is not None:
        acc_dict = accounts.set_index('account_id').to_dict('index')
        for acc, attrs in acc_dict.items():
            if acc in G:
                for k, v in attrs.items():
                    if k != 'account_id':
                        G.nodes[acc][k] = v
    
    # Добавляем рёбра (суммируем по парам отправитель-получатель)
    edge_weights = tx_filtered.groupby(['sender_id', 'recipient_id']).agg(
        total_amount=('amount', 'sum'),
        tx_count=('amount', 'count'),
        avg_amount=('amount', 'mean'),
        max_amount=('amount', 'max'),
    ).reset_index()
    
    for _, row in edge_weights.iterrows():
        G.add_edge(row['sender_id'], row['recipient_id'],
                   weight=row['total_amount'],
                   tx_count=row['tx_count'],
                   avg_amount=row['avg_amount'],
                   max_amount=row['max_amount'])
    
    print(f"  Граф: {G.number_of_nodes()} узлов, {G.number_of_edges()} рёбер")
    return G


def compute_graph_features(G: nx.DiGraph,
                           known_fraud_accounts: set = None) -> pd.DataFrame:
    """
    Вычисляет графовые признаки для каждого узла.
    
    Args:
        G: транзакционный граф
        known_fraud_accounts: set известных фрод-аккаунтов
        
    Returns:
        DataFrame с графовыми признаками на узел
    """
    nodes = list(G.nodes())
    n_nodes = len(nodes)
    
    features = defaultdict(list)
    
    print("  [Graph Features] Вычисление PageRank...")
    # PageRank (направленный)
    try:
        pagerank = nx.pagerank(G, alpha=0.85, weight='weight', max_iter=200)
    except nx.PowerIterationFailedConvergence:
        pagerank = nx.pagerank(G, alpha=0.85, weight='weight', max_iter=300)
    
    print("  [Graph Features] Вычисление degree-центральностей...")
    out_degree = dict(G.out_degree(weight='weight'))
    in_degree = dict(G.in_degree(weight='weight'))
    out_degree_unweighted = dict(G.out_degree())
    in_degree_unweighted = dict(G.in_degree())
    
    print("  [Graph Features] Вычисление кластеризации...")
    # Коэффициент кластеризации (для неориентированной версии)
    G_undirected = G.to_undirected()
    # Для больших графов считаем на выборке
    clustering = {}
    for node in nodes:
        try:
            clustering[node] = nx.clustering(G_undirected, node)
        except:
            clustering[node] = 0.0
    
    print("  [Graph Features] Вычисление betweenness centrality...")
    # Betweenness (выборочно, ~30% узлов для больших графов)
    if n_nodes > 3000:
        k = min(1000, n_nodes)
        betweenness = nx.betweenness_centrality(G_undirected, k=k, seed=RANDOM_SEED)
        # Для остальных узлов ставим 0
        betweenness = {n: betweenness.get(n, 0.0) for n in nodes}
    else:
        betweenness = nx.betweenness_centrality(G, seed=RANDOM_SEED)
    
    print("  [Graph Features] Community detection (Louvain)...")
    # Louvain community detection
    try:
        from networkx.algorithms.community import louvain_communities
        communities = louvain_communities(G_undirected, seed=RANDOM_SEED)
        community_id = {}
        for cid, comm in enumerate(communities):
            for node in comm:
                community_id[node] = cid
    except Exception as e:
        print(f"  [WARN] Community detection failed: {e}. Использую connected components.")
        comps = list(nx.connected_components(G_undirected))
        community_id = {}
        for cid, comp in enumerate(comps):
            for node in comp:
                community_id[node] = cid
    
    # Размер сообщества
    community_sizes = defaultdict(int)
    for cid in community_id.values():
        community_sizes[cid] += 1
    
    # Bridge nodes (articulation points)
    print("  [Graph Features] Поиск bridge-узлов...")
    if n_nodes < 10000:
        bridges = set(nx.articulation_points(G_undirected))
    else:
        bridges = set()
    
    # Shortest path to known fraud (multi-source BFS)
    print("  [Graph Features] Multi-source BFS до известных фрод-узлов...")
    from collections import deque
    
    sp_to_fraud = {node: -1 for node in nodes}
    sp_to_fraud_1hop = {node: -1 for node in nodes}
    sp_to_fraud_2hop = {node: -1 for node in nodes}
    
    if known_fraud_accounts:
        known_fraud_in_graph = known_fraud_accounts & set(nodes)
        
        if known_fraud_in_graph:
            # Multi-source BFS: start from ALL known fraud nodes
            dist_map = {node: 0 for node in known_fraud_in_graph}
            queue = deque((node, 0) for node in known_fraud_in_graph)
            visited = set(known_fraud_in_graph)
            
            while queue:
                current, d = queue.popleft()
                if d >= 6:  # лимит
                    continue
                for neighbor in G_undirected.neighbors(current):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        nd = d + 1
                        dist_map[neighbor] = nd
                        queue.append((neighbor, nd))
            
            for node in nodes:
                d = dist_map.get(node, -1)
                sp_to_fraud[node] = d
                if d == 0:
                    sp_to_fraud_1hop[node] = 0
                    sp_to_fraud_2hop[node] = 0
                elif d > 0:
                    sp_to_fraud_1hop[node] = d if d <= 3 else -1
                    sp_to_fraud_2hop[node] = d
    
    # Собираем всё
    print("  [Graph Features] Сборка DataFrame...")
    for node in nodes:
        features['account_id'].append(node)
        features['pagerank'].append(pagerank.get(node, 0.0))
        features['out_degree_weighted'].append(out_degree.get(node, 0))
        features['in_degree_weighted'].append(in_degree.get(node, 0))
        features['out_degree'].append(out_degree_unweighted.get(node, 0))
        features['in_degree'].append(in_degree_unweighted.get(node, 0))
        features['clustering_coef'].append(clustering.get(node, 0.0))
        features['betweenness'].append(betweenness.get(node, 0.0))
        features['community_id'].append(community_id.get(node, -1))
        features['community_size'].append(community_sizes.get(community_id.get(node, -1), 1))
        features['is_bridge'].append(1 if node in bridges else 0)
        features['shortest_path_to_fraud_1hop'].append(sp_to_fraud_1hop.get(node, -1))
        features['shortest_path_to_fraud_2hop'].append(sp_to_fraud_2hop.get(node, -1))
    
    df = pd.DataFrame(features)
    return df


def merge_graph_features(transactions: pd.DataFrame,
                         graph_features: pd.DataFrame) -> pd.DataFrame:
    """
    Добавляет графовые признаки к таблице транзакций.
    Для sender и recipient отдельно.
    """
    print("\n  [Merge] Добавление графовых признаков...")
    
    # Мерджим для отправителя
    sender_cols = {c: f'sender_{c}' for c in graph_features.columns if c != 'account_id'}
    sender_features = graph_features.rename(columns={'account_id': 'sender_id', **sender_cols})
    df = transactions.merge(sender_features, on='sender_id', how='left')
    
    # Мерджим для получателя
    recipient_cols = {c: f'recipient_{c}' for c in graph_features.columns if c != 'account_id'}
    recipient_features = graph_features.rename(columns={'account_id': 'recipient_id', **recipient_cols})
    df = df.merge(recipient_features, on='recipient_id', how='left')
    
    # Пары: какие признаки между sender и recipient
    for col in ['total_amount', 'tx_count', 'avg_amount', 'max_amount']:
        if col in G_edge_features:
            prefix = f'edge_{col}'
            df[prefix] = 0
            for idx, row in df.iterrows():
                pair = (row['sender_id'], row['recipient_id'])
                df.at[idx, prefix] = G_edge_features[pair].get(col, 0)
    
    return df


# Глобальный кэш для edge features
G_edge_features = {}


def extract_edge_features(G: nx.DiGraph) -> pd.DataFrame:
    """
    Извлекает признаки пар (sender, recipient) из графа.
    """
    global G_edge_features
    print("\n  [Edge Features] Извлечение...")
    
    edges_data = []
    for u, v, data in G.edges(data=True):
        edges_data.append({
            'sender_id': u,
            'recipient_id': v,
            'edge_total_amount': data.get('weight', 0),
            'edge_tx_count': data.get('tx_count', 0),
            'edge_avg_amount': data.get('avg_amount', 0),
            'edge_max_amount': data.get('max_amount', 0),
        })
        G_edge_features[(u, v)] = data
    
    return pd.DataFrame(edges_data)


if __name__ == '__main__':
    print("Тестирование графовых признаков...")
    from data_generation import main as gen_data
    accounts, transactions, labels = gen_data()
    
    G = build_transaction_graph(transactions, accounts)
    print(f"Узлов: {G.number_of_nodes()}, Рёбер: {G.number_of_edges()}")
    
    # Известные фрод-аккаунты
    fraud_accounts = set(accounts[accounts['is_fraud_account']]['account_id'])
    print(f"Известных фрод-аккаунтов: {len(fraud_accounts)}")
    
    graph_features = compute_graph_features(G, fraud_accounts)
    print(f"Графовых признаков: {graph_features.shape[1]-1}")
    print(f"Узлов с признаками: {len(graph_features)}")
    
    edge_features = extract_edge_features(G)
    print(f"Edge-признаков: {len(edge_features)}")
    
    print("\n✓ Графовая компонента работает!")
