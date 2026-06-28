"""
Модель: обучение LightGBM, оценка, анализ ошибок.
"""

import numpy as np
import pandas as pd
import os
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_recall_curve, roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score, confusion_matrix,
    classification_report, roc_curve
)
import lightgbm as lgb
import joblib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    TEST_SIZE, VAL_SIZE, LGBM_PARAMS,
    RANDOM_SEED, DATA_DIR, MODELS_DIR, ASSETS_DIR
)
from feature_engineering import load_data, create_tabular_features, prepare_features
from graph_features import (
    build_transaction_graph, compute_graph_features,
    extract_edge_features
)


def train_model(X_train, y_train, X_val, y_val, params=None):
    """Обучает LightGBM модель с early stopping."""
    if params is None:
        params = {**LGBM_PARAMS}
    
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    model = lgb.train(
        params,
        train_data,
        valid_sets=[val_data],
        valid_names=['val'],
        callbacks=[
            lgb.early_stopping(50),
            lgb.log_evaluation(0),
        ]
    )
    
    print(f"  Лучшая итерация: {model.best_iteration}")
    print(f"  Val AUC: {model.best_score['val']['auc']:.4f}")
    
    return model


def evaluate_model(model, X_test, y_test, threshold=None):
    """Детальная оценка с выбором оптимального порога по F2."""
    y_prob = model.predict(X_test)
    
    if threshold is None:
        precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
        f2_scores = []
        for p, r in zip(precisions[:-1], recalls[:-1]):
            if p + r > 0:
                f2 = 5 * p * r / (4 * p + r)
            else:
                f2 = 0
            f2_scores.append(f2)
        optimal_idx = np.argmax(f2_scores)
        threshold = thresholds[optimal_idx]
    
    y_pred = (y_prob >= threshold).astype(int)
    
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    
    metrics = {
        'threshold': float(threshold),
        'roc_auc': float(roc_auc_score(y_test, y_prob)),
        'pr_auc': float(average_precision_score(y_test, y_prob)),
        'precision': float(precision_score(y_test, y_pred)),
        'recall': float(recall_score(y_test, y_pred)),
        'f1': float(f1_score(y_test, y_pred)),
        'f2': float(5 * precision_score(y_test, y_pred) * recall_score(y_test, y_pred) /
                    (4 * precision_score(y_test, y_pred) + recall_score(y_test, y_pred) + 1e-10)),
        'true_negatives': int(tn),
        'false_positives': int(fp),
        'false_negatives': int(fn),
        'true_positives': int(tp),
        'false_positive_rate': float(fp / (fp + tn)),
        'fraud_capture_rate': float(tp / (tp + fn)),
    }
    
    print(f"\n{'='*50}")
    print("ОЦЕНКА МОДЕЛИ")
    print(f"{'='*50}")
    print(f"ROC-AUC:          {metrics['roc_auc']:.4f}")
    print(f"PR-AUC:           {metrics['pr_auc']:.4f}")
    print(f"Threshold:        {threshold:.4f}")
    print(f"Precision:        {metrics['precision']:.4f}")
    print(f"Recall (Capture): {metrics['recall']:.4f}")
    print(f"F1:               {metrics['f1']:.4f}")
    print(f"F2:               {metrics['f2']:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  TN: {tn:>6}  FP: {fp:>6}  (FPR: {metrics['false_positive_rate']:.4f})")
    print(f"  FN: {fn:>6}  TP: {tp:>6}  (Capture: {metrics['fraud_capture_rate']:.4f})")
    
    return metrics, y_prob, y_pred


def plot_curves(y_test, y_prob, save_path=None):
    """Графики ROC и Precision-Recall."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = roc_auc_score(y_test, y_prob)
    axes[0].plot(fpr, tpr, label=f'ROC-AUC = {roc_auc:.4f}')
    axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.3)
    axes[0].set_xlabel('Доля ложных срабатываний (FPR)')
    axes[0].set_ylabel('Доля верных обнаружений (TPR)')
    axes[0].set_title('ROC-кривая')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    precisions, recalls, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    axes[1].plot(recalls, precisions, label=f'PR-AUC = {pr_auc:.4f}')
    axes[1].axhline(y=y_test.mean(), color='r', linestyle='--',
                    alpha=0.5, label=f'Baseline = {y_test.mean():.4f}')
    axes[1].set_xlabel('Полнота (Recall)')
    axes[1].set_ylabel('Точность (Precision)')
    axes[1].set_title('Precision-Recall кривая')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nГрафик сохранён: {save_path}")
    
    plt.close()


def analyze_errors(y_test, y_prob, X_test, threshold, feature_names):
    """Анализ ошибок модели: FP и FN."""
    y_pred = (y_prob >= threshold).astype(int)
    
    fp_mask = (y_pred == 1) & (y_test == 0)
    fn_mask = (y_pred == 0) & (y_test == 1)
    
    fp_count = fp_mask.sum()
    fn_count = fn_mask.sum()
    
    print(f"\n{'='*50}")
    print("АНАЛИЗ ОШИБОК")
    print(f"{'='*50}")
    print(f"False Positives: {fp_count} ({fp_count/len(y_test)*100:.2f}%)")
    print(f"False Negatives: {fn_count} ({fn_count/len(y_test)*100:.2f}%)")
    
    if fp_count > 0:
        fp_confidence = y_prob[fp_mask]
        print(f"\n  False Positives — средняя уверенность: {fp_confidence.mean():.4f}")
        top_fp_idx = np.argsort(y_prob[fp_mask])[-5:][::-1]
        if len(top_fp_idx) > 0:
            print(f"\n  Топ-3 самых уверенных FP:")
            for i, idx in enumerate(top_fp_idx[:3]):
                actual_idx = np.where(fp_mask)[0][idx]
                print(f"    #{i+1}: уверенность={y_prob[fp_mask][idx]:.4f}")
                row = X_test.iloc[actual_idx]
                top_feats = row.sort_values(ascending=False).head(5)
                print(f"    Топ признаков: {dict(top_feats)}\n")
    
    if fn_count > 0:
        fn_confidence = y_prob[fn_mask]
        print(f"\n  False Negatives — средняя уверенность: {fn_confidence.mean():.4f}")
        top_fn_idx = np.argsort(y_prob[fn_mask])[:5]
        if len(top_fn_idx) > 0:
            print(f"\n  Топ-3 FN (модель уверена, что легитим, а это фрод):")
            for i, idx in enumerate(top_fn_idx[:3]):
                actual_idx = np.where(fn_mask)[0][idx]
                print(f"    #{i+1}: уверенность={y_prob[fn_mask][idx]:.4f}")
                row = X_test.iloc[actual_idx]
                top_feats = row.sort_values(ascending=False).head(5)
                print(f"    Топ признаков: {dict(top_feats)}\n")
    
    print(f"\n  📊 Гипотезы по ошибкам:")
    print(f"    FP (ложные срабатывания):")
    print(f"      - Новые клиенты с крупными переводами маскируются под фрод")
    print(f"      - Не хватает поведенческих признаков (скорость набора, биометрия)")
    print(f"      - Outliers в графовых признаках (изолированные, но честные узлы)")
    print(f"    FN (пропущенный фрод):")
    print(f"      - Социальная инженерия — жертва сама переводит, все признаки легитимны")
    print(f"      - Новые фрод-паттерны, которых не было в обучении (concept drift)")
    print(f"      - Суммы в пределах нормы для отправителя")
    
    return fp_mask, fn_mask


FEATURE_NAMES_RU = {
    # Transaction
    'hour_of_day': 'Час дня',
    'is_night': 'Ночное время',
    'is_weekend': 'Выходной день',
    'log_amount': 'Лог суммы',
    'amount_percentile': 'Перцентиль суммы',
    'amount_to_balance_ratio': 'Сумма / Баланс',
    'is_new_recipient': 'Новый получатель',
    'category_transfer': 'Категория: перевод',
    # Sender tabular
    'sender_account_age_days': 'Возраст аккаунта (отпр.)',
    'sender_kyc_level_int': 'Уровень KYC (отпр.)',
    'sender_balance': 'Баланс (отпр.)',
    'sender_days_since_last_tx': 'Дней без tx (отпр.)',
    'sender_device_count_30d': 'Устройств за 30д (отпр.)',
    'sender_avg_tx_amount': 'Средняя сумма tx (отпр.)',
    'sender_max_tx_amount': 'Макс. сумма tx (отпр.)',
    'log_sender_balance': 'Лог баланса (отпр.)',
    # Recipient tabular
    'recipient_account_age_days': 'Возраст аккаунта (получ.)',
    'recipient_kyc_level_int': 'Уровень KYC (получ.)',
    'recipient_balance': 'Баланс (получ.)',
    'recipient_days_since_last_tx': 'Дней без tx (получ.)',
    'recipient_device_count_30d': 'Устройств за 30д (получ.)',
    'log_recipient_balance': 'Лог баланса (получ.)',
    # Sender graph
    'sender_pagerank': 'PageRank (отпр.)',
    'sender_clustering_coef': 'Кластеризация (отпр.)',
    'sender_out_degree_weighted': 'Исх. степень (взв., отпр.)',
    'sender_in_degree_weighted': 'Вх. степень (взв., отпр.)',
    'sender_out_degree': 'Исходящая степень (отпр.)',
    'sender_in_degree': 'Входящая степень (отпр.)',
    'sender_betweenness': 'Betweenness (отпр.)',
    'sender_community_size': 'Размер сообщества (отпр.)',
    'sender_is_bridge': 'Bridge-узел (отпр.)',
    'sender_shortest_path_to_fraud_1hop': 'Путь до фрода ≤3 (отпр.)',
    'sender_shortest_path_to_fraud_2hop': 'Путь до фрода ≤6 (отпр.)',
    # Recipient graph
    'recipient_pagerank': 'PageRank (получ.)',
    'recipient_clustering_coef': 'Кластеризация (получ.)',
    'recipient_out_degree_weighted': 'Исх. степень (взв., пол.)',
    'recipient_in_degree_weighted': 'Вх. степень (взв., пол.)',
    'recipient_out_degree': 'Исходящая степень (пол.)',
    'recipient_in_degree': 'Входящая степень (пол.)',
    'recipient_betweenness': 'Betweenness (получ.)',
    'recipient_community_size': 'Размер сообщества (получ.)',
    'recipient_is_bridge': 'Bridge-узел (получ.)',
    'recipient_shortest_path_to_fraud_1hop': 'Путь до фрода ≤3 (пол.)',
    'recipient_shortest_path_to_fraud_2hop': 'Путь до фрода ≤6 (пол.)',
    # Edge
    'edge_total_amount': 'Сумма между парой',
    'edge_tx_count': 'Кол-во tx в паре',
    'edge_avg_amount': 'Средняя сумма в паре',
    'edge_max_amount': 'Макс. сумма в паре',
}


def feature_importance_analysis(model, feature_names, save_path=None):
    """Анализ важности признаков с графиком."""
    importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importance(importance_type='gain'),
    }).sort_values('importance', ascending=False)
    
    print(f"\n{'='*50}")
    print("ВАЖНОСТЬ ПРИЗНАКОВ (топ-20)")
    print(f"{'='*50}")
    for i, row in importance.head(20).iterrows():
        ru_name = FEATURE_NAMES_RU.get(row['feature'], row['feature'])
        print(f"  {ru_name:45s} {row['importance']:.4f}")
    
    if save_path:
        fig, ax = plt.subplots(figsize=(10, 8))
        top = importance.head(20)
        colors = ['#4CAF50' if any(g in f for g in ['pagerank', 'shortest_path', 'degree',
                                                    'clustering', 'community', 'bridge', 'edge_',
                                                    'betweenness'])
                  else '#2196F3' for f in top['feature']]
        bars = ax.barh(range(len(top)), top['importance'], color=colors)
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels([FEATURE_NAMES_RU.get(f, f) for f in top['feature']])
        ax.set_xlabel('Важность (Gain)')
        ax.set_title('Важность признаков — топ-20')
        
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#4CAF50', label='Графовые признаки'),
            Patch(facecolor='#2196F3', label='Табличные признаки'),
        ]
        ax.legend(handles=legend_elements, loc='lower right')
        ax.invert_yaxis()
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nГрафик важности сохранён: {save_path}")
        plt.close()
    
    return importance


def full_pipeline(use_graph=True):
    """
    Полный пайплайн: данные → фичи → обучение → оценка.
    """
    print(f"\n{'='*60}")
    print("FULL PIPELINE: Fraud Detection P2P Payments")
    print(f"{'='*60}")
    
    # 1. Загрузка
    print("\n[1/6] Загрузка данных...")
    accounts, transactions, labels = load_data()
    print(f"  Аккаунтов: {len(accounts):,}")
    print(f"  Транзакций: {len(transactions):,}")
    print(f"  Фрод: {labels['label'].sum():,} / {len(labels):,} ({labels['label'].mean()*100:.2f}%)")
    
    # 2. Табличные признаки
    print("\n[2/6] Создание табличных признаков...")
    df = create_tabular_features(transactions, accounts)
    print(f"  Shape: {df.shape}")
    
    # 3. Графовые признаки
    if use_graph:
        print("\n[3/6] Построение графа и вычисление графовых признаков...")
        known_fraud = set(accounts[accounts['is_fraud_account']]['account_id'])
        print(f"  Известных фрод-аккаунтов: {len(known_fraud)}")
        
        G = build_transaction_graph(transactions, accounts)
        graph_features = compute_graph_features(G, known_fraud)
        print(f"  Графовых признаков на узел: {len(graph_features.columns) - 1}")
        
        edge_features = extract_edge_features(G)
        print(f"  Edge-признаков: {len(edge_features):,}")
        
        # Merge: sender graph features
        sender_gf = graph_features.copy()
        sender_col_map = {c: f'sender_{c}' for c in sender_gf.columns if c != 'account_id'}
        sender_gf = sender_gf.rename(columns={**sender_col_map, 'account_id': 'sender_id'})
        df = df.merge(sender_gf, on='sender_id', how='left')
        
        # Merge: recipient graph features
        rec_gf = graph_features.copy()
        rec_col_map = {c: f'recipient_{c}' for c in rec_gf.columns if c != 'account_id'}
        rec_gf = rec_gf.rename(columns={**rec_col_map, 'account_id': 'recipient_id'})
        df = df.merge(rec_gf, on='recipient_id', how='left')
        
        # Merge: edge features
        df = df.merge(edge_features, on=['sender_id', 'recipient_id'], how='left')
        
        print(f"  Итоговый shape: {df.shape}")
    else:
        print("\n[3/6] Графовые признаки отключены.")
    
    # 4. Подготовка X, y
    print("\n[4/6] Подготовка фич для модели...")
    y = labels['label'].values
    X, feature_names = prepare_features(df, use_graph=use_graph)
    print(f"  X shape: {X.shape}")
    print(f"  Признаков: {len(feature_names)}")
    
    # 5. Разделение
    print("\n[5/6] Разделение и обучение...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    val_relative = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_relative,
        random_state=RANDOM_SEED, stratify=y_train
    )
    print(f"  Train: {len(X_train):,}, Val: {len(X_val):,}, Test: {len(X_test):,}")
    
    # 6. Обучение
    model = train_model(X_train, y_train, X_val, y_val)
    
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, 'lgbm_fraud_model.txt')
    model.save_model(model_path)
    print(f"\n  Модель сохранена: {model_path}")
    
    feat_path = os.path.join(MODELS_DIR, 'feature_names.json')
    with open(feat_path, 'w') as f:
        json.dump(feature_names, f)
    
    # 7. Оценка
    print("\n[6/6] Оценка модели...")
    metrics, y_prob, y_pred = evaluate_model(model, X_test, y_test)
    
    os.makedirs(ASSETS_DIR, exist_ok=True)
    plot_curves(y_test, y_prob, save_path=os.path.join(ASSETS_DIR, 'curves.png'))
    analyze_errors(y_test, y_prob, X_test, metrics['threshold'], feature_names)
    importance = feature_importance_analysis(
        model, feature_names,
        save_path=os.path.join(ASSETS_DIR, 'feature_importance.png')
    )
    
    metrics_path = os.path.join(MODELS_DIR, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nМетрики сохранены: {metrics_path}")
    
    print(f"\n{'='*60}")
    print("✓ PIPELINE COMPLETE")
    print(f"{'='*60}")
    
    return model, metrics, importance, X_test, y_test, y_prob


if __name__ == '__main__':
    model, metrics, importance, X_test, y_test, y_prob = full_pipeline(use_graph=True)
