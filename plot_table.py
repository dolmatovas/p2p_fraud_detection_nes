import matplotlib.pyplot as plt
import pandas as pd
import os
from src.config import ASSETS_DIR

# Данные для таблицы (топ-10 из твоего лога feature importance)
data = [
    ("Час дня", "Мошенники часто действуют ночью"),
    ("Кластеризация (отпр.)", "Фрод-аккаунты образуют плотные группы"),
    ("Ночное время", "Переводы в ночные часы рискованны"),
    ("Кол-во tx в паре", "Частые микропереводы = дропы"),
    ("Макс. сумма tx (отпр.)", "Аномально крупный перевод"),
    ("Средняя сумма tx (отпр.)", "Отклонение от нормы"),
    ("Кластеризация (получ.)", "Получатель в плотной группе"),
    ("Исх. степень (взв., отпр.)", "Много исходящих переводов = организатор"),
    ("Категория: перевод", "Основной канал фрода"),
    ("Лог суммы", "Выявление выбросов")
]

df = pd.DataFrame(data, columns=["Признак", "Почему важен"])

# Рисуем таблицу
fig, ax = plt.subplots(figsize=(10, 5))
ax.axis('tight')
ax.axis('off')

table = ax.table(cellText=df.values, colLabels=df.columns,
                 cellLoc='left', loc='center',
                 colWidths=[0.35, 0.65])

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 1.5)

# Стиль
for (i, j), cell in table.get_celld().items():
    if i == 0:
        cell.set_facecolor('#2c3e50')
        cell.set_text_props(color='white', fontweight='bold')
    elif i % 2 == 0:
        cell.set_facecolor('#ecf0f1')
    else:
        cell.set_facecolor('#ffffff')

plt.title('Ключевые признаки модели (топ-10)', fontsize=14, fontweight='bold', pad=20)

# Сохраняем
os.makedirs(ASSETS_DIR, exist_ok=True)
save_path = os.path.join(ASSETS_DIR, 'features_table.png')
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Таблица сохранена: {save_path}")
plt.close()