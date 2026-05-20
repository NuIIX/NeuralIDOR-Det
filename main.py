"""
Модуль запуска конвейера обнаружения аномалий NeuralIDOR.

Этот скрипт объединяет этапы предварительной обработки данных, разведочного анализа (EDA),
визуализации, обучения гибридной модели на основе Transformer + MLP, обучения базовых моделей
(CatBoost и Autoencoder), визуализации динамики обучения, извлечения карт внимания (XAI)
и оценки производительности моделей на новых (отложенных) данных.
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from data_analyzer import DataAnalyzer
from model import TransformerAnomalyModel, AutoencoderAnomalyModel


def main():
    """
    Основная функция для запуска всего конвейера обнаружения аномалий.

    Выполняет следующие шаги последовательно:
    1. Инициализация и парсинг аргументов командной строки (пути к данным, параметры обучения).
    2. Создание директории для сохранения графиков и визуализаций.
    3. Инициализация анализатора данных DataAnalyzer, загрузка данных, проведение EDA,
       кодирование признаков, заполнение пропусков методом KNN и подготовка пакетов для обучения.
    4. Генерация графиков распределения характеристик поведения сессий и сложности графов вызовов.
    5. Инициализация и обучение гибридной модели TransformerAnomalyModel (мультимодальный Transformer + MLP).
    6. Обучение базовой модели классификации CatBoostClassifier.
    7. Обучение полносвязного автокодировщика AutoencoderAnomalyModel для ненаправленного поиска аномалий.
    8. Визуализация и сохранение графиков динамики функции потерь и метрик точности обучения.
    9. Извлечение и построение тепловой карты матрицы внимания (Attention Map) для аномального примера (XAI).
    10. Запуск инференса на отложенном (ранее невидимом) наборе данных всеми тремя моделями.
    11. Расчет и вывод итоговой таблицы сравнения метрик (Accuracy, ROC-AUC, F1-Score) на внешнем тестовом наборе.
    """
    parser = argparse.ArgumentParser(description="NeuralIDOR Anomaly Detection Pipeline")
    parser.add_argument("--data_dir", type=str, default="./data/Access_behavior_anomaly_dataset",
                        help="Path to the directory containing the dataset files")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of epochs to train the model")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size for training")
    parser.add_argument("--show_plots", action="store_true",
                        help="Show interactive plot windows during execution")
    args = parser.parse_args()

    plots_dir = "./plots"
    os.makedirs(plots_dir, exist_ok=True)

    csv_file = os.path.join(args.data_dir, 'supervised_dataset.csv')
    json_file = os.path.join(args.data_dir, 'supervised_call_graphs.json')
    remaining_csv = os.path.join(args.data_dir, 'remaining_behavior_ext.csv')
    remaining_json = os.path.join(args.data_dir, 'remaining_call_graphs.json')

    print(f"Dataset location: {args.data_dir}")
    print(f"CSV File: {csv_file}")
    print(f"JSON File: {json_file}")
    print(f"Remaining Test CSV: {remaining_csv}")
    print(f"Remaining Test JSON: {remaining_json}\n")

    analyzer = DataAnalyzer(csv_file, json_file)
    analyzer.check_gpu()
    analyzer.load_data()
    analyzer.perform_eda()
    analyzer.encode_categorical()
    analyzer.handle_missing_knn()
    bundle = analyzer.prepare_for_training()

    print("--- GENERATING DATA VISUALIZATIONS ---")

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    sns.boxplot(ax=axes[0], x='classification', y='inter_api_access_duration(sec)', data=analyzer.df)
    axes[0].set_title('API Access Duration by Class')
    axes[0].set_yscale('log')

    sns.scatterplot(ax=axes[1], x='sequence_length(count)', y='api_access_uniqueness',
                    hue='classification', data=analyzer.df, alpha=0.5)
    axes[1].set_title('Sequence vs Uniqueness')

    sns.violinplot(ax=axes[2], x='classification', y='num_unique_apis', data=analyzer.df)
    axes[2].set_title('Unique APIs Distribution')

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'behavior_visualizations.png'))
    print(f"Saved: {os.path.join(plots_dir, 'behavior_visualizations.png')}")
    if args.show_plots:
        plt.show()
    plt.close()

    if analyzer.json_data:
        edge_counts = [len(item.get('call_graph', [])) for item in analyzer.json_data]
        plt.figure(figsize=(10, 5))
        sns.histplot(edge_counts, bins=50, kde=True, color='teal')
        plt.title('Call Graph Complexity Distribution')
        plt.xlabel('Edge Count')
        plt.ylabel('Frequency')
        plt.savefig(os.path.join(plots_dir, 'call_graph_complexity.png'))
        print(f"Saved: {os.path.join(plots_dir, 'call_graph_complexity.png')}")
        if args.show_plots:
            plt.show()
        plt.close()

    expert = TransformerAnomalyModel(
        tabular_shape=bundle['X_train_tab'].shape[1],
        vocab_size=len(analyzer.vocab),
        max_seq_len=analyzer.max_seq_len
    )
    hist = expert.train(
        X_train_tab=bundle['X_train_tab'],
        X_train_seq=bundle['X_train_seq'],
        y_train=bundle['y_train'],
        X_val_tab=bundle['X_test_tab'],
        X_val_seq=bundle['X_test_seq'],
        y_val=bundle['y_test'],
        epochs=args.epochs,
        batch_size=args.batch_size
    )

    print("\n--- TRAINING CATBOOST BASELINE CLASSIFIER ---")
    cat_model = CatBoostClassifier(iterations=200, learning_rate=0.05, depth=6, verbose=0, random_seed=42)
    cat_model.fit(bundle['X_train_tab'], bundle['y_train'])
    cat_val_preds = cat_model.predict(bundle['X_test_tab'])
    cat_val_probs = cat_model.predict_proba(bundle['X_test_tab'])[:, 1]

    print("\n--- TRAINING UNSUPERVISED AUTOENCODER ---")
    X_train_normal = bundle['X_train_tab'][bundle['y_train'] == 0]
    X_val_normal = bundle['X_test_tab'][bundle['y_test'] == 0]
    ae_model = AutoencoderAnomalyModel(input_dim=X_train_normal.shape[1], latent_dim=4, dropout=0.1)
    ae_model.fit(X_train_normal, X_val_normal, epochs=20, batch_size=args.batch_size)

    print("\n--- VISUALIZING TRAINING HISTORY ---")
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(hist.history['loss'], label='Train')
    plt.plot(hist.history['val_loss'], label='Val')
    plt.title('Loss Dynamics')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(hist.history['accuracy'], label='Train')
    plt.plot(hist.history['val_accuracy'], label='Val')
    plt.title('Accuracy Dynamics')
    plt.legend()
    plt.savefig(os.path.join(plots_dir, 'training_history.png'))
    print(f"Saved: {os.path.join(plots_dir, 'training_history.png')}")
    if args.show_plots:
        plt.show()
    plt.close()

    print("\n--- EXTRACTING ATTENTION MAPS (XAI) ---")
    val_preds = expert.model.predict([bundle['X_test_tab'], bundle['X_test_seq']]).flatten()
    outlier_indices = np.where((bundle['y_test'] == 1) & (val_preds > 0.8))[0]
    if len(outlier_indices) > 0:
        target_idx = outlier_indices[0]
        print(f"STATUS: Extracting attention weights for validation sample index {target_idx}")
        pred_prob, att_scores = expert.explain_model.predict([
            bundle['X_test_tab'][target_idx:target_idx+1],
            bundle['X_test_seq'][target_idx:target_idx+1]
        ])
        att_matrix = np.mean(att_scores[0], axis=0)

        active_tokens = bundle['X_test_seq'][target_idx]
        non_zero = np.where(active_tokens > 0)[0]
        max_len_to_plot = min(int(non_zero[-1]) + 1, 20) if len(non_zero) > 0 else 10

        sliced_matrix = att_matrix[:max_len_to_plot, :max_len_to_plot]

        inv_vocab = {v: k for k, v in analyzer.vocab.items()}
        inv_vocab[0] = '<PAD>'
        inv_vocab[1] = '<UNK>'

        tick_labels = [inv_vocab.get(token, f"Token {token}") for token in active_tokens[:max_len_to_plot]]
        short_labels = [lbl[:8] if len(lbl) > 8 else lbl for lbl in tick_labels]

        plt.figure(figsize=(10, 8))
        sns.heatmap(sliced_matrix, xticklabels=short_labels, yticklabels=short_labels, cmap="viridis", annot=True, fmt=".2f")
        plt.title(f"Transformer Attention Heatmap (Session Outlier Prob: {pred_prob[0][0]:.4f})")
        plt.xlabel("API Node (To)")
        plt.ylabel("API Node (From)")
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'attention_map.png'))
        print(f"Saved: {os.path.join(plots_dir, 'attention_map.png')}")
        if args.show_plots:
            plt.show()
        plt.close()

    print("\n--- RUNNING INFERENCE ON UNSEEN DATASET ---")
    x_final_tab, x_final_seq, raw_info = analyzer.prepare_test_data(remaining_csv, remaining_json)

    preds = expert.model.predict([x_final_tab, x_final_seq])
    labels = (preds > 0.5).astype(int).flatten()

    cat_final_preds = cat_model.predict(x_final_tab)
    cat_final_probs = cat_model.predict_proba(x_final_tab)[:, 1]

    ae_final_preds = ae_model.predict_anomalies(x_final_tab)
    ae_final_errors = ae_model.compute_reconstruction_error(x_final_tab)

    raw_info['model_prediction'] = labels
    raw_info['model_prediction_name'] = raw_info['model_prediction'].map({0: 'normal', 1: 'outlier'})

    print("\n--- FINAL CLASSIFICATION REPORT (HYBRID TRANSFORMER) ---")
    if 'behavior' in raw_info.columns:
        print(raw_info.groupby(['behavior', 'model_prediction_name']).size().unstack(fill_value=0))

    plt.figure(figsize=(12, 6))
    if 'behavior_type' in raw_info.columns:
        sns.countplot(x='behavior_type', hue='model_prediction_name', data=raw_info)
        plt.title('Final Behavioral Classification Results')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'final_classification_results.png'))
        print(f"Saved: {os.path.join(plots_dir, 'final_classification_results.png')}")
        if args.show_plots:
            plt.show()
    plt.close()

    if 'behavior_type' in raw_info.columns:
        y_true_final = (raw_info['behavior_type'] != 'normal').astype(int).values

        trans_acc = accuracy_score(y_true_final, labels)
        trans_auc = roc_auc_score(y_true_final, preds)
        trans_f1 = f1_score(y_true_final, labels)

        cb_acc = accuracy_score(y_true_final, cat_final_preds)
        cb_auc = roc_auc_score(y_true_final, cat_final_probs)
        cb_f1 = f1_score(y_true_final, cat_final_preds)

        ae_acc_f = accuracy_score(y_true_final, ae_final_preds)
        ae_auc_f = roc_auc_score(y_true_final, ae_final_errors)
        ae_f1_f = f1_score(y_true_final, ae_final_preds)

        print("\n=== MODEL PERFORMANCE COMPARISON (EXTERNAL TEST SET) ===")
        comparison_df = pd.DataFrame({
            'Metric': ['Accuracy', 'ROC-AUC', 'F1-Score'],
            'Hybrid Transformer (Supervised)': [f"{trans_acc:.4f}", f"{trans_auc:.4f}", f"{trans_f1:.4f}"],
            'CatBoost (Supervised Baseline)': [f"{cb_acc:.4f}", f"{cb_auc:.4f}", f"{cb_f1:.4f}"],
            'Autoencoder (Unsupervised Baseline)': [f"{ae_acc_f:.4f}", f"{ae_auc_f:.4f}", f"{ae_f1_f:.4f}"]
        })
        print(comparison_df.to_string(index=False))


if __name__ == "__main__":
    main()

