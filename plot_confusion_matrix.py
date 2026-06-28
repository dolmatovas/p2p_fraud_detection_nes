import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from src.config import ASSETS_DIR

# Данные из твоего лога
tn = 19578
fp = 22
fn = 13
tp = 387

# Матрица
cm = np.array([[tn, fp],
               [fn, tp]])

# Метки
labels = np.array([['TN\n19578', 'FP\n22'],
                   ['FN\n13', 'TP\n387']])

# Рисуем тепловую карту
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=labels, fmt='', cmap='Blues', cbar=False,
            xticklabels=['Предсказано: Легитим', 'Предсказано: Фрод'],
            yticklabels=['Реально: Легитим', 'Реально: Фрод'],
            annot_kws={'size': 14, 'weight': 'bold'},
            linewidths=2, linecolor='white', square=True)

# Дополнительные подписи с метриками
precision = tp / (tp + fp)
recall = tp / (tp + fn)
accuracy = (tp + tn) / (tp + tn + fp + fn)
f1 = 2 * precision * recall / (precision + recall)

textstr = f'Precision: {precision:.3f}\nRecall: {recall:.3f}\nF1: {f1:.3f}\nAccuracy: {accuracy:.3f}'
props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
ax.text(1.02, 0.95, textstr, transform=ax.transAxes, fontsize=10,
        verticalalignment='top', bbox=props)

plt.title('Confusion Matrix (оценка на тестовой выборке)', fontsize=14, pad=20)
plt.tight_layout()

# Сохраняем
os.makedirs(ASSETS_DIR, exist_ok=True)
save_path = os.path.join(ASSETS_DIR, 'confusion_matrix.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Confusion Matrix сохранена: {save_path}")
plt.close()