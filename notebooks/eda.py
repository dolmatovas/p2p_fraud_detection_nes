"""
EDA — Exploratory Data Analysis для проекта Fraud Detection.

Запуск:
    jupyter nbconvert --to notebook --execute notebooks/eda.py
    # или открыть в Jupyter
"""

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.getcwd()), 'src'))

from config import DATA_DIR

# %%
accounts = pd.read_csv(os.path.join(DATA_DIR, 'accounts.csv'))
transactions = pd.read_csv(os.path.join(DATA_DIR, 'transactions.csv'))
labels = pd.read_csv(os.path.join(DATA_DIR, 'labels.csv'))

# %%
print("=== ACCOUNTS ===")
print(f"Shape: {accounts.shape}")
print(accounts.describe(include='all'))
print(f"\nFraud accounts: {accounts['is_fraud_account'].sum()} ({accounts['is_fraud_account'].mean()*100:.1f}%)")
print(f"\nKYC distribution:\n{accounts['kyc_level'].value_counts()}")

# %%
print("\n=== TRANSACTIONS ===")
print(f"Shape: {transactions.shape}")
print(f"Fraud rate: {labels['label'].mean()*100:.2f}%")
print(f"\nAmount stats:\n{transactions['amount'].describe()}")

# %%
# Amount distribution by fraud
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

df = transactions.copy()
df['is_fraud'] = labels['label'].values

axes[0].hist(df[df['is_fraud']==0]['amount'], bins=50, alpha=0.7, label='Legit', density=True)
axes[0].hist(df[df['is_fraud']==1]['amount'], bins=50, alpha=0.7, label='Fraud', density=True)
axes[0].set_xlabel('Amount')
axes[0].set_ylabel('Density')
axes[0].set_title('Amount Distribution')
axes[0].legend()

sns.boxplot(data=df, x='is_fraud', y='amount', ax=axes[1])
axes[1].set_yscale('log')
axes[1].set_title('Amount by Fraud (log scale)')

plt.tight_layout()
plt.savefig('eda_amount_dist.png', dpi=150)
plt.show()

# %%
# Hour analysis
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

fraud = df[df['is_fraud']==1]
legit = df[df['is_fraud']==0]

axes[0].hist(legit['hour_of_day'], bins=24, alpha=0.7, label='Legit', density=True)
axes[0].hist(fraud['hour_of_day'], bins=24, alpha=0.7, label='Fraud', density=True)
axes[0].set_xlabel('Hour')
axes[0].set_ylabel('Density')
axes[0].set_title('Transaction Hour Distribution')
axes[0].legend()

# Fraud rate by hour
fraud_rate = df.groupby('hour_of_day')['is_fraud'].mean()
axes[1].plot(fraud_rate.index, fraud_rate.values, 'o-', color='red')
axes[1].axhline(y=df['is_fraud'].mean(), color='gray', linestyle='--', alpha=0.5, label='Avg fraud rate')
axes[1].set_xlabel('Hour')
axes[1].set_ylabel('Fraud Rate')
axes[1].set_title('Fraud Rate by Hour')
axes[1].legend()

plt.tight_layout()
plt.savefig('eda_hour_dist.png', dpi=150)
plt.show()

# %%
print("\n=== FRAUD ANALYSIS ===")
print(f"Fraud by hour (top):")
print(fraud_rate.sort_values(ascending=False).head(5))

print(f"\nFraud by category:")
print(df.groupby('category')['is_fraud'].agg(['count', 'mean']).sort_values('mean', ascending=False))

# %%
# Account age vs fraud
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

df_with_accounts = df.merge(accounts[['account_id', 'account_age_days']], 
                            left_on='sender_id', right_on='account_id', how='left')

axes[0].hist(df_with_accounts[df_with_accounts['is_fraud']==0]['account_age_days'],
             bins=50, alpha=0.7, label='Legit', density=True)
axes[0].hist(df_with_accounts[df_with_accounts['is_fraud']==1]['account_age_days'],
             bins=50, alpha=0.7, label='Fraud', density=True)
axes[0].set_xlabel('Account Age (days)')
axes[0].set_ylabel('Density')
axes[0].set_title('Sender Account Age')
axes[0].legend()

# KYC vs fraud
kyc_fraud = df.merge(accounts[['account_id', 'kyc_level']],
                      left_on='sender_id', right_on='account_id', how='left')
kyc_rates = kyc_fraud.groupby('kyc_level')['is_fraud'].mean()
axes[1].bar(kyc_rates.index, kyc_rates.values)
axes[1].set_xlabel('KYC Level')
axes[1].set_ylabel('Fraud Rate')
axes[1].set_title('Fraud Rate by KYC Level')

plt.tight_layout()
plt.savefig('eda_account_features.png', dpi=150)
plt.show()

print("\nFraud by KYC level:")
print(kyc_rates)

# %%
print("\n✅ EDA complete")
