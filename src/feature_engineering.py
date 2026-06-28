"""
Feature Engineering: объединение табличных и графовых признаков.
"""

import numpy as np
import pandas as pd
import os
from typing import Tuple

from config import DATA_DIR, USE_GRAPH_FEATURES


def load_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Загружает данные."""
    accounts = pd.read_csv(os.path.join(DATA_DIR, 'accounts.csv'))
    transactions = pd.read_csv(os.path.join(DATA_DIR, 'transactions.csv'))
    labels = pd.read_csv(os.path.join(DATA_DIR, 'labels.csv'))
    return accounts, transactions, labels


def create_tabular_features(transactions: pd.DataFrame,
                            accounts: pd.DataFrame) -> pd.DataFrame:
    """
    Создаёт табличные признаки из транзакций и аккаунтов.
    """
    df = transactions.copy()
    
    # ── Признаки отправителя ──
    acc_sender = accounts.rename(columns={c: f'sender_{c}' for c in accounts.columns if c != 'account_id'})
    acc_sender = acc_sender.rename(columns={'account_id': 'sender_id'})
    
    # Базовая информация об аккаунтах
    sender_cols = ['sender_id', 'sender_account_age_days', 'sender_kyc_level',
                   'sender_balance', 'sender_days_since_last_tx', 'sender_country',
                   'sender_device_count_30d', 'sender_is_fraud_account']
    if 'is_fraud_account' in acc_sender.columns:
        df = df.merge(
            acc_sender[['sender_id', 'account_age_days', 'kyc_level', 'balance',
                        'days_since_last_tx', 'country', 'device_count_30d', 'is_fraud_account']],
            on='sender_id', how='left'
        )
        df = df.rename(columns={
            'account_age_days': 'sender_account_age_days',
            'kyc_level': 'sender_kyc_level',
            'balance': 'sender_balance',
            'days_since_last_tx': 'sender_days_since_last_tx',
            'country': 'sender_country',
            'device_count_30d': 'sender_device_count_30d',
            'is_fraud_account': 'sender_is_fraud_account',
        })
    else:
        df = df.merge(acc_sender, on='sender_id', how='left')
    
    # ── Признаки получателя ──
    acc_recipient = accounts.rename(columns={c: f'recipient_{c}' for c in accounts.columns if c != 'account_id'})
    acc_recipient = acc_recipient.rename(columns={'account_id': 'recipient_id'})
    
    recipient_cols = ['recipient_id', 'recipient_account_age_days', 'recipient_kyc_level',
                      'recipient_balance', 'recipient_days_since_last_tx', 'recipient_country',
                      'recipient_device_count_30d', 'recipient_is_fraud_account']
    if 'is_fraud_account' in accounts.columns:
        df = df.merge(
            accounts[['account_id', 'account_age_days', 'kyc_level', 'balance',
                      'days_since_last_tx', 'country', 'device_count_30d', 'is_fraud_account']],
            left_on='recipient_id', right_on='account_id', how='left', suffixes=('', '_r')
        )
        df = df.drop(columns=['account_id'])
        df = df.rename(columns={
            'account_age_days': 'recipient_account_age_days',
            'kyc_level': 'recipient_kyc_level',
            'balance': 'recipient_balance',
            'days_since_last_tx': 'recipient_days_since_last_tx',
            'country': 'recipient_country',
            'device_count_30d': 'recipient_device_count_30d',
            'is_fraud_account': 'recipient_is_fraud_account',
        })
    else:
        df = df.merge(acc_recipient, on='recipient_id', how='left')
    
    # ── Transaction-level признаки ──
    # amount перцентили по отправителю
    sender_stats = df.groupby('sender_id')['amount'].agg(
        sender_avg_tx_amount='mean',
        sender_std_tx_amount='std',
        sender_max_tx_amount='max',
        sender_min_tx_amount='min',
    ).fillna(0)
    df = df.merge(sender_stats, on='sender_id', how='left')
    
    df['amount_percentile'] = df.groupby('sender_id')['amount'].rank(pct=True)
    
    # Новый ли получатель для отправителя
    sender_recipient_history = df.groupby('sender_id')['recipient_id'].apply(set).reset_index()
    sender_recipient_history.columns = ['sender_id', 'known_recipients']
    
    df = df.merge(sender_recipient_history, on='sender_id', how='left')
    df['is_new_recipient'] = df.apply(
        lambda r: 1 if r['recipient_id'] not in r['known_recipients'] - {r['recipient_id']} else 0,
        axis=1
    )
    
    # Временные признаки
    df['is_night'] = (df['hour_of_day'] < 6).astype(int)
    df['is_weekend'] = ((df['day_offset'] % 7) >= 5).astype(int)
    
    # Соотношение суммы к балансу
    df['amount_to_balance_ratio'] = df['amount'] / (df['sender_balance'] + 1)
    df['amount_to_balance_ratio'] = df['amount_to_balance_ratio'].clip(0, 100)
    
    # KYC encoding
    kyc_map = {'basic': 0, 'verified': 1, 'premium': 2}
    df['sender_kyc_level_int'] = df['sender_kyc_level'].map(kyc_map).fillna(0)
    df['recipient_kyc_level_int'] = df['recipient_kyc_level'].map(kyc_map).fillna(0)
    
    # Log-трансформации
    df['log_amount'] = np.log1p(df['amount'])
    df['log_sender_balance'] = np.log1p(df['sender_balance'])
    df['log_recipient_balance'] = np.log1p(df['recipient_balance'])
    
    # Удаляем временные колонки
    df.drop(columns=['known_recipients'], inplace=True)
    
    return df


def get_tabular_feature_columns() -> list:
    """Возвращает список табличных признаков для модели."""
    return [
        # Transaction
        'log_amount', 'hour_of_day', 'is_night', 'is_weekend',
        'category', 'amount_percentile',
        'is_new_recipient', 'amount_to_balance_ratio',
        # Sender
        'sender_account_age_days', 'sender_kyc_level_int',
        'sender_balance', 'sender_days_since_last_tx',
        'sender_device_count_30d',
        'sender_avg_tx_amount', 'sender_max_tx_amount',
        'log_sender_balance',
        # Recipient
        'recipient_account_age_days', 'recipient_kyc_level_int',
        'recipient_balance', 'recipient_days_since_last_tx',
        'recipient_device_count_30d',
        'log_recipient_balance',
        # Same country
    ]


def get_graph_feature_columns() -> list:
    """Возвращает список графовых признаков для модели."""
    return [
        # Sender graph features
        'sender_pagerank', 'sender_out_degree_weighted',
        'sender_in_degree_weighted', 'sender_out_degree',
        'sender_in_degree', 'sender_clustering_coef',
        'sender_betweenness', 'sender_community_size',
        'sender_is_bridge',
        'sender_shortest_path_to_fraud_1hop',
        'sender_shortest_path_to_fraud_2hop',
        # Recipient graph features
        'recipient_pagerank', 'recipient_out_degree_weighted',
        'recipient_in_degree_weighted', 'recipient_out_degree',
        'recipient_in_degree', 'recipient_clustering_coef',
        'recipient_betweenness', 'recipient_community_size',
        'recipient_is_bridge',
        'recipient_shortest_path_to_fraud_1hop',
        'recipient_shortest_path_to_fraud_2hop',
        # Edge features
        'edge_total_amount', 'edge_tx_count',
        'edge_avg_amount', 'edge_max_amount',
    ]


def prepare_features(df: pd.DataFrame, use_graph: bool = USE_GRAPH_FEATURES) -> Tuple[pd.DataFrame, list]:
    """
    Подготавливает X, y и список фич.
    
    Returns:
        X, feature_columns
    """
    tab_feats = get_tabular_feature_columns()
    graph_feats = get_graph_feature_columns() if use_graph else []
    
    all_feats = tab_feats + graph_feats
    
    # Убираем те, которых нет в df
    available_feats = [c for c in all_feats if c in df.columns]
    
    X = df[available_feats].copy()
    
    # Обработка пропусков
    for c in X.columns:
        if X[c].dtype == 'object':
            X[c] = X[c].fillna('unknown')
        else:
            X[c] = X[c].fillna(0)
    
    # One-hot encoding категорий
    categorical_cols = []
    for c in X.columns:
        dt = X[c].dtype
        if dt == 'object' or 'string' in str(dt).lower() or 'str' in str(dt).lower():
            categorical_cols.append(c)
    if categorical_cols:
        print(f"  [FE] One-hot encoding: {categorical_cols}")
        X = pd.get_dummies(X, columns=categorical_cols, drop_first=True, dtype=int)
    
    # Приводим всё к float
    for c in X.columns:
        if X[c].dtype in ('bool', 'int64', 'int32', 'int8'):
            X[c] = X[c].astype('float32')
        elif X[c].dtype == 'object' or 'string' in str(X[c].dtype).lower():
            print(f"  [WARN] Strings found after encoding: column '{c}' (dtype={X[c].dtype}) — converting")
            X[c] = pd.to_numeric(X[c], errors='coerce').fillna(0).astype('float32')
        elif 'category' in str(X[c].dtype).lower():
            print(f"  [WARN] Category dtype after encoding: column '{c}' — dropping")
            X = X.drop(columns=[c])
    
    # Финальная проверка
    remaining_str = [c for c in X.columns if X[c].dtype not in ('float64', 'float32', 'int64', 'int32', 'bool')]
    if remaining_str:
        print(f"  [WARN] Unexpected types: {[(c, str(X[c].dtype)) for c in remaining_str]}")
        for c in remaining_str:
            X[c] = pd.to_numeric(X[c], errors='coerce').fillna(0).astype('float32')
    
    return X, list(X.columns)


if __name__ == '__main__':
    print("Тестирование Feature Engineering...")
    accounts, transactions, labels = load_data()
    
    print(f"Аккаунтов: {len(accounts)}")
    print(f"Транзакций: {len(transactions)}")
    print(f"Фрод: {labels['label'].sum()} / {len(labels)} ({labels['label'].mean()*100:.2f}%)")
    
    df = create_tabular_features(transactions, accounts)
    X, feats = prepare_features(df, use_graph=False)
    print(f"\nТабличных признаков: {len(feats)}")
    print(f"X shape: {X.shape}")
    
    print("\n✓ Feature Engineering работает!")
