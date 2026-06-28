"""
План мониторинга и метрики стабильности модели в продакшене.

Реализует:
- PSI (Population Stability Index) для детекции data drift
- Мониторинг распределений признаков
- Простейший детектор concept drift
"""

import numpy as np
import pandas as pd
import json
import os
from datetime import datetime
from typing import Dict, List, Optional
from scipy.stats import ks_2samp, wasserstein_distance

from config import MODELS_DIR


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """
    Population Stability Index.
    
    PSI > 0.1 → data drift detected
    PSI > 0.25 → сильный drift, требуется переобучение
    
    Args:
        expected: референсное распределение (из train set)
        actual: текущее распределение (из prod)
        bins: количество бакетов
    
    Returns:
        PSI значение
    """
    # Строим границы бакетов по expected
    eps = 1e-6
    percentiles = np.linspace(0, 100, bins + 1)[1:-1]
    bin_edges = np.percentile(expected, percentiles)
    bin_edges = np.concatenate([[np.min(expected) - eps], bin_edges, [np.max(expected) + eps]])
    
    expected_counts, _ = np.histogram(expected, bins=bin_edges)
    actual_counts, _ = np.histogram(actual, bins=bin_edges)
    
    expected_pct = expected_counts / expected_counts.sum()
    actual_pct = actual_counts / actual_counts.sum()
    
    # PSI формула
    psi_value = np.sum((actual_pct - expected_pct) * np.log(actual_pct / (expected_pct + eps) + eps))
    
    return float(psi_value)


def compute_psi_per_feature(
    train_df: pd.DataFrame,
    prod_df: pd.DataFrame,
    feature_names: List[str]
) -> Dict[str, float]:
    """
    Вычисляет PSI для каждого признака.
    
    Returns:
        dict {feature_name: psi_value}
    """
    psi_scores = {}
    
    for feat in feature_names:
        if feat not in train_df.columns or feat not in prod_df.columns:
            continue
        
        train_vals = train_df[feat].values
        prod_vals = prod_df[feat].values
        
        if train_vals.dtype.kind in ('i', 'f'):  # numeric
            psi = compute_psi(train_vals, prod_vals)
        else:
            # Для категориальных: считаем по долям значений
            eps = 1e-6
            all_cats = set(train_vals) | set(prod_vals)
            train_pct = {c: (train_vals == c).mean() for c in all_cats}
            prod_pct = {c: (prod_vals == c).mean() for c in all_cats}
            
            psi = sum(
                (prod_pct[c] + eps) * np.log((prod_pct[c] + eps) / (train_pct[c] + eps))
                for c in all_cats
            )
        
        psi_scores[feat] = psi
    
    return psi_scores


def check_feature_ranges(
    train_df: pd.DataFrame,
    prod_df: pd.DataFrame,
    feature_names: List[str]
) -> Dict[str, Dict]:
    """
    Проверяет выход признаков за пределы train-распределения.
    """
    alerts = {}
    
    for feat in feature_names:
        if feat not in train_df.columns or feat not in prod_df.columns:
            continue
        
        if train_df[feat].dtype.kind not in ('i', 'f'):
            continue
        
        train_min, train_max = train_df[feat].min(), train_df[feat].max()
        prod_min, prod_max = prod_df[feat].min(), prod_df[feat].max()
        
        oob_frac = ((prod_df[feat] < train_min) | (prod_df[feat] > train_max)).mean()
        
        if oob_frac > 0.05:  # >5% значений за пределами train range
            alerts[feat] = {
                'train_range': [float(train_min), float(train_max)],
                'prod_range': [float(prod_min), float(prod_max)],
                'out_of_bounds_frac': float(oob_frac),
                'severity': 'HIGH' if oob_frac > 0.2 else 'MEDIUM',
            }
    
    return alerts


def compute_model_metrics_drift(
    train_pred_dist: np.ndarray,
    prod_pred_dist: np.ndarray
) -> Dict:
    """
    Проверяет дрифт в распределении предсказаний модели.
    """
    psi = compute_psi(train_pred_dist, prod_pred_dist)
    ks_stat, ks_pval = ks_2samp(train_pred_dist, prod_pred_dist)
    wasser = wasserstein_distance(train_pred_dist, prod_pred_dist)
    
    return {
        'prediction_psi': psi,
        'ks_statistic': float(ks_stat),
        'ks_pvalue': float(ks_pval),
        'wasserstein_distance': float(wasser),
        'mean_shift': float(prod_pred_dist.mean() - train_pred_dist.mean()),
        'drift_detected': psi > 0.1,
    }


def generate_monitoring_report(
    train_data: pd.DataFrame,
    prod_data: pd.DataFrame,
    feature_names: List[str],
    train_pred: np.ndarray,
    prod_pred: np.ndarray,
    save_path: Optional[str] = None
) -> Dict:
    """
    Генерирует полный отчёт мониторинга.
    """
    print(f"\n{'='*50}")
    print("МОНИТОРИНГ МОДЕЛИ")
    print(f"{'='*50}")
    
    # 1. PSI по фичам
    print("\n[1/4] PSI по признакам...")
    psi_scores = compute_psi_per_feature(train_data, prod_data, feature_names)
    
    drifted_features = {k: v for k, v in sorted(psi_scores.items(), key=lambda x: x[1], reverse=True)
                        if v > 0.1}
    
    if drifted_features:
        print(f"  ⚠️ Data drift detected в {len(drifted_features)} признаках:")
        for feat, psi in list(drifted_features.items())[:10]:
            severity = '🔴' if psi > 0.25 else '🟡'
            print(f"    {severity} {feat}: PSI={psi:.4f}")
    else:
        print("  ✅ Data drift не обнаружен")
    
    # 2. Out-of-bounds
    print("\n[2/4] Проверка диапазонов...")
    range_alerts = check_feature_ranges(train_data, prod_data, feature_names)
    
    if range_alerts:
        print(f"  ⚠️ Нарушены диапазоны в {len(range_alerts)} признаках:")
        for feat, alert in list(range_alerts.items())[:5]:
            print(f"    {'🔴' if alert['severity']=='HIGH' else '🟡'} {feat}: "
                  f"{alert['out_of_bounds_frac']*100:.1f}% вне диапазона")
    else:
        print("  ✅ Все признаки в рамках диапазонов")
    
    # 3. Drift предсказаний
    print("\n[3/4] Drift предсказаний...")
    pred_drift = compute_model_metrics_drift(train_pred, prod_pred)
    
    if pred_drift['drift_detected']:
        print(f"  ⚠️ Drift в предсказаниях: PSI={pred_drift['prediction_psi']:.4f}, "
              f"сдвиг среднего={pred_drift['mean_shift']:.4f}")
    else:
        print(f"  ✅ Распределение предсказаний стабильно (PSI={pred_drift['prediction_psi']:.4f})")
    
    # 4. Summary
    print(f"\n[4/4] Сводка")
    report = {
        'timestamp': datetime.now().isoformat(),
        'drifted_features': drifted_features if drifted_features else {},
        'range_alerts': range_alerts,
        'prediction_drift': pred_drift,
        'n_train_samples': len(train_data),
        'n_prod_samples': len(prod_data),
        'n_features': len(feature_names),
        'n_drifted_features': len(drifted_features),
        'n_range_alerts': len(range_alerts),
    }
    
    status = '✅ STABLE' if (len(drifted_features) == 0 and len(range_alerts) == 0) else \
             '🟡 MINOR DRIFT' if (len(drifted_features) <= 3 and len(range_alerts) <= 3) else \
             '🔴 SIGNIFICANT DRIFT'
    
    report['status'] = status
    print(f"\n  Статус: {status}")
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        print(f"  Отчёт сохранён: {save_path}")
    
    return report


def print_monitoring_plan():
    """Печатает план мониторинга для продакшена."""
    print(f"""
{'='*60}
ПЛАН МОНИТОРИНГА В ПРОДАКШЕНЕ
{'='*60}

Уровень 1 — Infrastructure (SRE)
├── Время инференса: Prometheus + Grafana | порог >500ms p99
├── Доступность: Uptime check | порог <99.9%
└── Kafka lag: Prometheus | порог >10K сообщений

Уровень 2 — Data Quality (Data Engineer)
├── Missing values rate: >5% → алерт
├── Feature distribution drift: PSI ежедневно | порог >0.1
├── Out-of-bound features: >5% вне диапазона
└── Graph staleness: >10 мин без обновления

Уровень 3 — Model Performance (ML Engineer)
├── Fraud Capture Rate: ежедневно | порог <80%
├── False Positive Rate: ежедневно | порог >3%
├── PSI предсказаний: ежедневно | порог >0.1
├── SHAP importance drift: еженедельно
└── Feature importance drift: еженедельно

Уровень 4 — Business Impact (Risk Manager)
├── Chargeback rate: weekly | порог >0.03%
├── Customer complaint rate: weekly | порог >0.1%
└── Реальная экономия vs прогноз: monthly | порог <80%

Процесс реагирования на алерт:
1. ML Engineer on-call получает алерт
2. Если PSI/data drift → Data Engineer → retrain pipeline
3. Если Capture Rate падает → Investigate → retrain or rollback
4. Если Timeout → SRE → scale up
5. Если бизнес-метрика аномальна → Risk team review
""")


if __name__ == '__main__':
    print_monitoring_plan()
