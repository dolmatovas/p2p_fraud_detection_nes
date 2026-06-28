"""
Генерация синтетических данных: аккаунты + транзакции.

Генерация реалистична: lognormal распределения сумм,
экспоненциальное распределение возраста аккаунтов,
контролируемая фрод-структура в виде кластеров.
"""

import numpy as np
import pandas as pd
from scipy.stats import lognorm
from config import (
    N_ACCOUNTS, N_TRANSACTIONS, FRAUD_RATE,
    N_FRAUD_CLUSTERS, DAYS_HISTORY, RANDOM_SEED,
    DATA_DIR
)
import os

np.random.seed(RANDOM_SEED)


def generate_accounts(n: int = N_ACCOUNTS) -> pd.DataFrame:
    """Генерация аккаунтов."""
    n_fraud_base = int(n * 0.03)  # 3% аккаунтов — изначально фродовые
    
    account_ids = [f'ACC_{i:06d}' for i in range(n)]
    
    # Возраст аккаунта: экспоненциальное, но не <1 дня
    age_days = np.clip(np.random.exponential(365, n).astype(int), 1, DAYS_HISTORY)
    
    # KYC уровни
    kyc_levels = np.random.choice(['basic', 'verified', 'premium'], n, p=[0.3, 0.5, 0.2])
    
    # Баланс (логнормальное распределение)
    balances = np.clip(lognorm.rvs(s=1.5, scale=5000, size=n).astype(int), 0, 10_000_000)
    
    # Активность
    days_since_last_tx = np.clip(np.random.exponential(7, n).astype(int), 0, 90)
    
    # Страны
    countries = np.random.choice(['RU', 'KZ', 'BY', 'GE', 'AM', 'UZ', 'UA', 'DE', 'CY', 'GB', 'US', 'TH', 'AE', 'TR'],
                                  n, p=[0.45, 0.12, 0.08, 0.05, 0.05, 0.05, 0.04, 0.03, 0.03, 0.03, 0.02, 0.02, 0.02, 0.01])
    
    # Количество устройств (за 30 дней)
    device_count = np.clip(np.random.poisson(2, n).astype(int), 0, 20)
    
    # Флаг фрода на уровне аккаунта (изначально помеченные)
    is_fraud_account = np.zeros(n, dtype=bool)
    is_fraud_account[:n_fraud_base] = True
    np.random.shuffle(is_fraud_account)
    
    df = pd.DataFrame({
        'account_id': account_ids,
        'account_age_days': age_days,
        'kyc_level': kyc_levels,
        'balance': balances,
        'days_since_last_tx': days_since_last_tx,
        'country': countries,
        'device_count_30d': device_count,
        'is_fraud_account': is_fraud_account,
    })
    return df


def generate_fraud_structures():
    """
    Создаём структуру фрод-кластеров.
    Каждый кластер: [1 организатор, 2-5 дропов, 3-15 жертв]
    Возвращает список кортежей (organizer, [drops], [victims]).
    """
    clusters = []
    all_members = set()
    
    for _ in range(N_FRAUD_CLUSTERS):
        n_drops = np.random.randint(2, 6)
        n_victims = np.random.randint(3, 16)
        
        # Пытаемся не пересекаться
        org = len(all_members)
        drops = [org + 1 + i for i in range(n_drops)]
        victims = [drops[-1] + 1 + i for i in range(n_victims)]
        
        cluster_members = [org] + drops + victims
        if cluster_members[-1] >= N_ACCOUNTS:
            break
        
        all_members.update(cluster_members)
        clusters.append((org, drops, victims))
    
    return clusters


def generate_transactions(accounts: pd.DataFrame, fraud_clusters=None) -> pd.DataFrame:
    """
    Генерация транзакций.
    98% — нормальные, 2% — фрод.
    Фрод-транзакции генерируются внутри/из фрод-кластеров.
    """
    n = N_TRANSACTIONS
    normal_n = int(n * (1 - FRAUD_RATE))
    fraud_n = n - normal_n
    
    account_ids = accounts['account_id'].values
    n_accounts = len(account_ids)
    
    transactions = []
    
    # Helper для выбора случайной пары
    def random_pair(exclude_fraud=False, source_pool=None, target_pool=None):
        if source_pool is not None and target_pool is not None:
            s = np.random.choice(source_pool)
            t = np.random.choice(target_pool)
        else:
            s, t = np.random.choice(account_ids, 2, replace=False)
        return s, t
    
    # ── 1. Нормальные транзакции ──
    for _ in range(normal_n):
        sender, recipient = random_pair()
        amount = max(10, round(lognorm.rvs(s=1.0, scale=5000)))
        hour = np.random.randint(6, 23)  # mostly daytime
        day = np.random.randint(0, DAYS_HISTORY)
        category = np.random.choice(['transfer', 'payment', 'topup'], p=[0.7, 0.2, 0.1])
        device_id = f'DEV_{np.random.randint(1, 5000):05d}'
        ip_block = np.random.choice(['10.0', '10.1', '172.16', '192.168'], p=[0.4, 0.3, 0.2, 0.1])
        ip_suffix = f'{np.random.randint(1, 255)}.{np.random.randint(1, 255)}'
        ip_address = f'{ip_block}.{ip_suffix}'
        
        transactions.append({
            'sender_id': sender,
            'recipient_id': recipient,
            'amount': amount,
            'hour_of_day': hour,
            'day_offset': day,
            'category': category,
            'device_id': device_id,
            'ip_address': ip_address,
            'is_fraud': False,
        })
    
    # ── 2. Фрод-транзакции ──
    if fraud_clusters is None or len(fraud_clusters) == 0:
        # Fallback: random fraud
        for _ in range(fraud_n):
            sender, recipient = random_pair()
            amount = max(100, round(lognorm.rvs(s=1.5, scale=25000)))
            hour = np.random.randint(0, 6)  # ночью
            day = np.random.randint(0, DAYS_HISTORY)
            category = 'transfer'
            device_id = f'DEV_{np.random.randint(1, 5000):05d}'
            ip_block = np.random.choice(['10.0', '10.1', '172.16', '192.168'], p=[0.4, 0.3, 0.2, 0.1])
            ip_suffix = f'{np.random.randint(1, 255)}.{np.random.randint(1, 255)}'
            ip_address = f'{ip_block}.{ip_suffix}'
            
            transactions.append({
                'sender_id': sender,
                'recipient_id': recipient,
                'amount': amount,
                'hour_of_day': hour,
                'day_offset': day,
                'category': category,
                'device_id': device_id,
                'ip_address': ip_address,
                'is_fraud': True,
            })
    else:
        for idx, (org, drops, victims) in enumerate(fraud_clusters):
            actual_ids = [account_ids[i] for i in [org] + drops + victims]
            org_id = account_ids[org]
            drop_ids = [account_ids[d] for d in drops]
            victim_ids = [account_ids[v] for v in victims]
            
            # Сколько фрод-транзакций для этого кластера
            cluster_quota = max(1, fraud_n // len(fraud_clusters))
            
            for _ in range(cluster_quota):
                # Pattern: drops → victims (дропы выводят деньги жертвам) или внутри кластера
                if np.random.random() < 0.6:
                    # drops → specific victim
                    sender = np.random.choice(drop_ids)
                    recipient = np.random.choice(victim_ids)
                    amount = max(500, round(lognorm.rvs(s=1.2, scale=20000)))
                else:
                    # внутри кластера (разогрев)
                    pool = drop_ids + [org_id]
                    sender, recipient = np.random.choice(pool, 2, replace=False)
                    amount = max(50, round(lognorm.rvs(s=0.8, scale=5000)))
                
                choices = list(range(0, 6)) + list(range(22, 24))
                probs = [0.05] * 6 + [0.35] * 2  # 5% каждый ночной час, 35% каждый вечерний
                hour = np.random.choice(choices, p=probs)  # ночь + поздний вечер
                day = np.random.randint(0, DAYS_HISTORY)
                category = 'transfer'
                device_id = f'DEV_{np.random.randint(1, 500):05d}'
                ip_block = np.random.choice(['10.0', '10.1', '172.16', '192.168'], p=[0.2, 0.3, 0.2, 0.3])
                ip_suffix = f'{np.random.randint(1, 255)}.{np.random.randint(1, 255)}'
                ip_address = f'{ip_block}.{ip_suffix}'
                
                transactions.append({
                    'sender_id': sender,
                    'recipient_id': recipient,
                    'amount': amount,
                    'hour_of_day': hour,
                    'day_offset': day,
                    'category': category,
                    'device_id': device_id,
                    'ip_address': ip_address,
                    'is_fraud': True,
                })
        
        # Добиваем до fraud_n если не хватило
        while len([t for t in transactions if t['is_fraud']]) < fraud_n:
            sender, recipient = random_pair()
            amount = max(100, round(lognorm.rvs(s=1.5, scale=25000)))
            hour = np.random.randint(0, 6)
            day = np.random.randint(0, DAYS_HISTORY)
            category = 'transfer'
            device_id = f'DEV_{np.random.randint(1, 5000):05d}'
            ip_block = np.random.choice(['10.0', '10.1', '172.16', '192.168'], p=[0.2, 0.3, 0.2, 0.3])
            ip_suffix = f'{np.random.randint(1, 255)}.{np.random.randint(1, 255)}'
            ip_address = f'{ip_block}.{ip_suffix}'
            
            transactions.append({
                'sender_id': sender,
                'recipient_id': recipient,
                'amount': amount,
                'hour_of_day': hour,
                'day_offset': day,
                'category': category,
                'device_id': device_id,
                'ip_address': ip_address,
                'is_fraud': True,
            })
    
    df = pd.DataFrame(transactions)
    # Shuffle
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    return df


def create_ground_truth_labels(transactions: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    """
    Создаёт ground truth метки для обучения модели.
    Метка = 1, если is_fraud == True.
    """
    labels = transactions[['is_fraud']].copy()
    labels.rename(columns={'is_fraud': 'label'}, inplace=True)
    labels['label'] = labels['label'].astype(int)
    return labels


def main():
    print("=" * 60)
    print("Генерация синтетических данных")
    print("=" * 60)
    
    os.makedirs(DATA_DIR, exist_ok=True)
    
    print(f"\n[1/3] Генерация {N_ACCOUNTS} аккаунтов...")
    accounts = generate_accounts()
    print(f"  Аккаунты: {len(accounts)}")
    print(f"  Фрод-аккаунты: {accounts['is_fraud_account'].sum()} ({accounts['is_fraud_account'].mean()*100:.1f}%)")
    
    print(f"\n[2/3] Создание фрод-структур ({N_FRAUD_CLUSTERS} кластеров)...")
    fraud_clusters = generate_fraud_structures()
    print(f"  Создано кластеров: {len(fraud_clusters)}")
    
    print(f"\n[3/3] Генерация {N_TRANSACTIONS} транзакций...")
    transactions = generate_transactions(accounts, fraud_clusters)
    labels = create_ground_truth_labels(transactions, accounts)
    
    fraud_count = labels['label'].sum()
    print(f"  Всего транзакций: {len(transactions)}")
    print(f"  Фрод: {fraud_count} ({fraud_count/len(transactions)*100:.2f}%)")
    print(f"  Легитимных: {len(transactions) - fraud_count} ({(1-fraud_count/len(transactions))*100:.2f}%)")
    
    # Сохраняем
    accounts.to_csv(os.path.join(DATA_DIR, 'accounts.csv'), index=False)
    transactions.to_csv(os.path.join(DATA_DIR, 'transactions.csv'), index=False)
    labels.to_csv(os.path.join(DATA_DIR, 'labels.csv'), index=False)
    
    print(f"\n✓ Данные сохранены в {DATA_DIR}/")
    return accounts, transactions, labels


if __name__ == '__main__':
    main()
