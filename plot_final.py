import matplotlib.pyplot as plt
import numpy as np
import os
from src.config import ASSETS_DIR

fig, ax = plt.subplots(figsize=(12, 8))
ax.set_facecolor('#f8f9fa')
fig.patch.set_facecolor('#f8f9fa')

# Заголовок
ax.text(0.5, 0.92, '💰 КЛЮЧЕВОЙ РЕЗУЛЬТАТ', fontsize=24, fontweight='bold',
        ha='center', va='center', color='#2c3e50', transform=ax.transAxes)

# Основная цифра
ax.text(0.5, 0.72, '57 млн ₽', fontsize=80, fontweight='bold',
        ha='center', va='center', color='#27ae60', transform=ax.transAxes)

# Подпись
ax.text(0.5, 0.62, 'ЭКОНОМИЯ В МЕСЯЦ', fontsize=18, fontweight='bold',
        ha='center', va='center', color='#2c3e50', transform=ax.transAxes)

# Текст "было → стало"
ax.text(0.5, 0.50, 'Снижение потерь от фрода', fontsize=14,
        ha='center', va='center', color='#555', transform=ax.transAxes)

# Создаём горизонтальные полосы для визуализации снижения
y_pos = 0.42
bar_height = 0.04

# Полоса "было" (красная)
ax.barh(y_pos, 0.15, height=bar_height, color='#e74c3c', alpha=0.7, left=0)
ax.text(0.17, y_pos, 'Было: 0.15%', ha='center', va='center', fontsize=12,
        fontweight='bold', color='#e74c3c', transform=ax.transAxes)

# Полоса "стало" (зелёная)
ax.barh(y_pos - 0.08, 0.005, height=bar_height, color='#27ae60', alpha=0.7, left=0)
ax.text(0.055, y_pos - 0.08, 'Стало: 0.005%', ha='center', va='center', fontsize=12,
        fontweight='bold', color='#27ae60', transform=ax.transAxes)

# Стрелка
ax.text(0.5, 0.30, '⬇️ Снижение на 96.7%', fontsize=18, fontweight='bold',
        ha='center', va='center', color='#2c3e50', transform=ax.transAxes)

# Дополнительные иконки
ax.text(0.15, 0.15, '📊', fontsize=40, ha='center', va='center', transform=ax.transAxes)
ax.text(0.5, 0.15, '🤖', fontsize=40, ha='center', va='center', transform=ax.transAxes)
ax.text(0.85, 0.15, '🏦', fontsize=40, ha='center', va='center', transform=ax.transAxes)

# Подписи под иконками
ax.text(0.15, 0.08, 'Данные', fontsize=12, ha='center', va='center', color='#555', transform=ax.transAxes)
ax.text(0.5, 0.08, 'ML-модель', fontsize=12, ha='center', va='center', color='#555', transform=ax.transAxes)
ax.text(0.85, 0.08, 'Банк', fontsize=12, ha='center', va='center', color='#555', transform=ax.transAxes)

# Скрываем оси
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')

# Сохраняем
os.makedirs(ASSETS_DIR, exist_ok=True)
save_path = os.path.join(ASSETS_DIR, 'final_slide.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='#f8f9fa')
print(f"Финальный слайд сохранён: {save_path}")
plt.close()