"""
Pipeline — сквозной пайплайн: генерация данных → фичи → обучение → оценка.

Использование:
    python src/pipeline.py              # полный пайплайн с графовыми фичами
    python src/pipeline.py --no-graph   # без графовых фич для сравнения
"""

import argparse
import os
import sys
import time

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_generation import main as generate_data
from model import full_pipeline
from config import DATA_DIR


def run(use_graph: bool = True):
    """Сквозной запуск."""
    t_start = time.time()
    
    # Step 1: Generate or check data
    data_exists = all(
        os.path.exists(os.path.join(DATA_DIR, f))
        for f in ['accounts.csv', 'transactions.csv', 'labels.csv']
    )
    
    if not data_exists:
        print("\n[Pipeline] Данные не найдены. Генерация...")
        generate_data()
    else:
        print("\n[Pipeline] Данные найдены. Пропускаем генерацию.")
    
    # Step 2: Full pipeline
    if use_graph:
        print("\n[Pipeline] Запуск с графовыми признаками...")
    else:
        print("\n[Pipeline] Запуск БЕЗ графовых признаков (baseline)...")
    
    model, metrics, importance, X_test, y_test, y_prob = full_pipeline(use_graph=use_graph)
    
    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"✓ Pipeline выполнен за {elapsed:.1f} сек")
    print(f"{'='*60}")
    
    return model, metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Fraud Detection Pipeline')
    parser.add_argument('--no-graph', action='store_true',
                        help='Отключить графовые признаки (baseline)')
    parser.add_argument('--force-regenerate', action='store_true',
                        help='Перегенерировать данные')
    
    args = parser.parse_args()
    
    if args.force_regenerate:
        for f in ['accounts.csv', 'transactions.csv', 'labels.csv']:
            path = os.path.join(DATA_DIR, f)
            if os.path.exists(path):
                os.remove(path)
        print("Данные удалены. Будут перегенерированы.")
    
    run(use_graph=not args.no_graph)
