import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os
from src.config import ASSETS_DIR

fig, axes = plt.subplots(1, 3, figsize=(15, 6))
fig.suptitle('📊 Мониторинг модели в продакшене', fontsize=18, fontweight='bold', y=0.98)

# ======================================================
# Блок 1: Data Drift (PSI)
# ======================================================
ax1 = axes[0]
ax1.set_title('Data Drift (PSI)', fontsize=14, fontweight='bold', pad=15)

# PSI значения для разных признаков (зелёный/жёлтый/красный)
features = ['Сумма', 'Час дня', 'Возраст\nаккаунта', 'PageRank', 'KYC', 'Баланс']
psi_values = [0.02, 0.08, 0.15, 0.03, 0.05, 0.01]  # Зелёный: <0.1, Жёлтый: 0.1-0.25, Красный: >0.25

colors = ['green' if x < 0.1 else 'orange' if x < 0.25 else 'red' for x in psi_values]
bars = ax1.barh(features, psi_values, color=colors, edgecolor='white', linewidth=1.5)
ax1.axvline(x=0.1, color='orange', linestyle='--', alpha=0.7, label='Порог PSI=0.1')
ax1.axvline(x=0.25, color='red', linestyle='--', alpha=0.7, label='Критический PSI=0.25')
ax1.set_xlabel('PSI', fontsize=11)
ax1.set_xlim(0, 0.35)
ax1.legend(loc='lower right', fontsize=9)

# Добавляем текстовый статус
ax1.text(0.02, 0.95, '✅ Стабильно', transform=ax1.transAxes, fontsize=12,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))

# ======================================================
# Блок 2: Model Performance (Capture Rate & FPR)
# ======================================================
ax2 = axes[1]
ax2.set_title('Model Performance (7 дней)', fontsize=14, fontweight='bold', pad=15)

# 7 дней данных
days = ['День 1', 'День 2', 'День 3', 'День 4', 'День 5', 'День 6', 'День 7']
capture_rate = [95.2, 96.1, 95.8, 96.8, 96.5, 96.7, 96.75]  # вокруг вашей метрики
fpr = [0.15, 0.13, 0.14, 0.12, 0.11, 0.12, 0.11]  # вокруг вашей метрики

x = np.arange(len(days))
width = 0.35

bars1 = ax2.bar(x - width/2, capture_rate, width, label='Capture Rate (%)', color='#2ecc71', alpha=0.8)
bars2 = ax2.bar(x + width/2, fpr, width, label='FPR (%)', color='#e74c3c', alpha=0.8)

ax2.set_xlabel('Дни', fontsize=11)
ax2.set_ylabel('Процент (%)', fontsize=11)
ax2.set_xticks(x)
ax2.set_xticklabels(days, rotation=45, ha='right')
ax2.legend(loc='upper right')
ax2.axhline(y=85, color='green', linestyle='--', alpha=0.5, label='Цель Capture Rate >85%')
ax2.axhline(y=2, color='red', linestyle='--', alpha=0.5, label='Цель FPR <2%')

# Добавляем итоговую метку
ax2.text(0.02, 0.95, '✅ Превышает цели', transform=ax2.transAxes, fontsize=11,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))

# ======================================================
# Блок 3: Business Impact (экономия)
# ======================================================
ax3 = axes[2]
ax3.set_title('Business Impact', fontsize=14, fontweight='bold', pad=15)

# Метрики экономии
metrics = ['Потери до ML', 'Потери после ML', 'Экономия']
values = [112.5, 55.5, 57.0]  # млн ₽/мес
colors = ['#e74c3c', '#f39c12', '#2ecc71']

bars = ax3.bar(metrics, values, color=colors, edgecolor='white', linewidth=2)
ax3.set_ylabel('млн ₽ / месяц', fontsize=11)
ax3.axhline(y=0, color='black', linewidth=0.5)

# Добавляем значения на столбцы
for bar, val in zip(bars, values):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
             f'{val:.1f}', ha='center', va='bottom', fontweight='bold', fontsize=12)

# Добавляем процент экономии
ax3.text(0.5, 0.15, '⬇️ Снижение потерь на 50%', transform=ax3.transAxes,
         fontsize=14, fontweight='bold', color='green', ha='center',
         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

ax3.text(0.5, 0.05, f'💰 Экономия: {values[2]:.1f} млн ₽/мес', transform=ax3.transAxes,
         fontsize=13, fontweight='bold', color='#2c3e50', ha='center',
         bbox=dict(boxstyle='round', facecolor='#f1c40f', alpha=0.7))

# Общие настройки
plt.tight_layout()
plt.subplots_adjust(top=0.88)

# Сохраняем
os.makedirs(ASSETS_DIR, exist_ok=True)
save_path = os.path.join(ASSETS_DIR, 'dashboard.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Дашборд сохранён: {save_path}")
plt.close()