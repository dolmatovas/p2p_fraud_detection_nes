"""
Демо: быстрый показ работы прототипа.
"""

import numpy as np
import pandas as pd
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_generation import main as generate_data
from graph_features import build_transaction_graph, compute_graph_features, extract_edge_features
from feature_engineering import create_tabular_features, prepare_features
from model import evaluate_model, plot_curves, feature_importance_analysis
from monitoring import print_monitoring_plan

import lightgbm as lgb
from sklearn.model_selection import train_test_split
from config import DATA_DIR, MODELS_DIR, ASSETS_DIR, LGBM_PARAMS


def demo():
    print(f"""
{'='*60}
     🏦 FRAUD DETECTION DEMO — P2P Payments Digital Bank
{'='*60}
""")
    
    # 1. Data
    print("\n[1] Генерация данных...")
    accounts, transactions, labels = generate_data()
    print(f"    Аккаунты: {len(accounts):,}")
    print(f"    Транзакции: {len(transactions):,}")
    print(f"    Фрод: {labels['label'].sum():,} ({labels['label'].mean()*100:.2f}%)")
    
    # 2. Graph
    print("\n[2] Построение транзакционного графа...")
    G = build_transaction_graph(transactions, accounts)
    print(f"    Узлов: {G.number_of_nodes():,}")
    print(f"    Рёбер: {G.number_of_edges():,}")
    
    known_fraud = set(accounts[accounts['is_fraud_account']]['account_id'])
    gf = compute_graph_features(G, known_fraud)
    ef = extract_edge_features(G)
    
    # 3. Feature engineering
    print("\n[3] Feature engineering...")
    df = create_tabular_features(transactions, accounts)
    
    # Merge graph features - sender
    sender_gf = gf.rename(columns=dict(
        {c: f'sender_{c}' for c in gf.columns if c != 'account_id'},
        account_id='sender_id'
    ))
    df = df.merge(sender_gf, on='sender_id', how='left')
    
    # Merge graph features - recipient
    rec_gf = gf.rename(columns=dict(
        {c: f'recipient_{c}' for c in gf.columns if c != 'account_id'},
        account_id='recipient_id'
    ))
    df = df.merge(rec_gf, on='recipient_id', how='left')
    
    # Edge features
    df = df.merge(ef, on=['sender_id', 'recipient_id'], how='left')
    
    print(f"\n    Total cols after merge: {df.shape[1]}")
    
    # 4. Prepare
    print("\n[4] Подготовка X/y...")
    X, feature_names = prepare_features(df, use_graph=True)
    y = labels['label'].values
    print(f"    X: {X.shape}, features: {len(feature_names)}")
    
    # 5. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.125, random_state=42, stratify=y_train
    )
    
    print(f"    Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")
    
    # 6. Train
    print("\n[5] Обучение LightGBM...")
    params = {**LGBM_PARAMS}
    model = lgb.train(
        params,
        lgb.Dataset(X_train, label=y_train),
        valid_sets=[lgb.Dataset(X_val, label=y_val, reference=lgb.Dataset(X_train, label=y_train))],
        valid_names=['val'],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )
    
    print(f"\n    ✓ Best iteration: {model.best_iteration}")
    print(f"    ✓ Val AUC: {model.best_score.get('val', {}).get('auc', 'N/A')}")
    
    # 7. Evaluate
    print("\n[6] Оценка...")
    metrics, y_prob, y_pred = evaluate_model(model, X_test, y_test)
    
    os.makedirs(ASSETS_DIR, exist_ok=True)
    plot_curves(y_test, y_prob, save_path=os.path.join(ASSETS_DIR, 'demo_curves.png'))
    
    # 8. Feature importance
    print("\n[7] Важность признаков...")
    feature_importance_analysis(model, feature_names,
                                 save_path=os.path.join(ASSETS_DIR, 'demo_feature_importance.png'))
    
    # 9. Graph feature analysis
    print(f"\n[8] Графовые признаки в топе:")
    importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importance(importance_type='gain')
    }).sort_values('importance', ascending=False)
    
    graph_feats = [c for c in importance['feature'] if any(g in c for g in 
        ['pagerank', 'shortest_path', 'degree', 'clustering', 'community', 'bridge', 'edge_', 'betweenness'])]
    graph_imp = importance[importance['feature'].isin(graph_feats)].head(5)
    for _, row in graph_imp.iterrows():
        print(f"      • {row['feature']}: {row['importance']:.4f}")
    
    # 10. Business metrics
    print(f"\n[9] Бизнес-эффект:")
    avg_tx = df['amount'].median()
    prevented = metrics['true_positives'] * avg_tx
    missed_loss = metrics['false_negatives'] * avg_tx
    
    print(f"    Тестовых транзакций: {len(X_test):,}")
    print(f"    Поймано фрода: {metrics['true_positives']} / {int(y_test.sum())}")
    print(f"    Предотвращённые потери: ~{prevented:,.0f} ₽")
    print(f"    Пропущенный фрод: {metrics['false_negatives']} (~{missed_loss:,.0f} ₽)")
    
    # 11. Monitoring plan
    print(f"\n[10] План мониторинга:")
    print_monitoring_plan()
    
    # 12. Save
    os.makedirs(MODELS_DIR, exist_ok=True)
    model.save_model(os.path.join(MODELS_DIR, 'lgbm_fraud_model.txt'))
    
    print(f"\n{'='*60}")
    print("✅ DEMO COMPLETE")
    print(f"{'='*60}")


if __name__ == '__main__':
    demo()
