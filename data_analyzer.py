import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from typing import Dict, List, Optional
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from collections import Counter

# Set seaborn theme and default figure size
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

class DataAnalyzer:
    """
    Класс DataAnalyzer предназначен для полного цикла обработки данных.
    Включает загрузку, первичный анализ, очистку от пропусков, кодирование
    категориальных признаков и подготовку выборок для обучения нейронной сети.
    """
    def __init__(self, csv_path: str, json_path: str):
        """
        Инициализация анализатора с путями к файлам и создание объектов
        трансформации данных.
        """
        self.csv_path = csv_path
        self.json_path = json_path
        self.df = None
        self.json_data = None
        self.knn_imputer = KNNImputer(n_neighbors=5)
        self.robust_scaler = RobustScaler()
        self.label_encoder = LabelEncoder()
        self.std_scaler = StandardScaler()
        self.feature_columns = None
        self.vocab = {}
        self.max_seq_len = 256
        self.json_map = {}

    def check_gpu(self) -> None:
        """
        Выполняет проверку аппаратного обеспечения. Определяет наличие
        графического процессора и настраивает динамическое выделение памяти.
        """
        print("--- STARTING HARDWARE VERIFICATION ---")
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                print(f"STATUS: GPU is available. Device info: {gpus[0]}")
            except RuntimeError as e:
                print(f"ERROR: GPU Configuration failed: {e}")
        else:
            print("STATUS: GPU not found. Falling back to CPU.")
        print("--- HARDWARE VERIFICATION COMPLETE ---\n")

    def load_data(self) -> None:
        """
        Загружает данные из CSV и JSON файлов. Проводит базовую очистку
        индексных колонок и проверяет целостность файлов.
        """
        print("--- STARTING DATA LOADING ---")
        try:
            if not os.path.exists(self.csv_path):
                raise FileNotFoundError(f"Missing CSV: {self.csv_path}")
            self.df = pd.read_csv(self.csv_path)
            if self.df.columns[0] in ['Unnamed: 0', '']:
                self.df = self.df.iloc[:, 1:]
            with open(self.json_path, 'r') as f:
                self.json_data = json.load(f)
            self.json_map = {item['_id']: item.get('call_graph', []) for item in self.json_data}
            
            # Build vocabulary of unique node IDs from training set
            nodes = set()
            for item in self.json_data:
                for edge in item.get('call_graph', []):
                    if edge.get('fromId'): nodes.add(edge.get('fromId'))
                    if edge.get('toId'): nodes.add(edge.get('toId'))
            # 0 is padding, 1 is unknown
            self.vocab = {node_id: idx + 2 for idx, node_id in enumerate(sorted(nodes))}
            
            print(f"SUCCESS: Loaded {len(self.df)} rows from CSV.")
            print(f"SUCCESS: Loaded {len(self.json_data)} objects from JSON.")
            print(f"SUCCESS: Built vocabulary with {len(self.vocab)} unique nodes.")
        except Exception as e:
            print(f"CRITICAL ERROR during loading: {e}")
        print("--- DATA LOADING COMPLETE ---\n")

    def _get_node_sequence(self, call_graph: Optional[List[Dict[str, str]]]) -> np.ndarray:
        """
        Преобразует граф вызовов в последовательность токенов API-узлов.
        """
        seq = []
        if call_graph:
            for edge in call_graph:
                from_idx = self.vocab.get(edge.get('fromId'), 1)
                to_idx = self.vocab.get(edge.get('toId'), 1)
                seq.extend([from_idx, to_idx])
        if len(seq) > self.max_seq_len:
            seq = seq[:self.max_seq_len]
        else:
            seq = seq + [0] * (self.max_seq_len - len(seq))
        return np.array(seq, dtype=np.int32)

    def perform_eda(self) -> None:
        """
        Проводит разведочный анализ данных. Выводит информацию о типах,
        статистические метрики и состояние пропущенных значений.
        """
        if self.df is None: return
        print("--- STARTING EXPLORATORY DATA ANALYSIS ---")
        print("DATASET SHAPE:", self.df.shape)
        print("\nCOLUMN DATA TYPES:")
        print(self.df.dtypes)
        print("\nMISSING VALUES PER COLUMN:")
        print(self.df.isnull().sum())
        print("\nDESCRIPTIVE STATISTICS:")
        print(self.df.describe())
        print("--- EDA COMPLETE ---\n")

    def detect_outliers_iqr(self, column: str) -> pd.DataFrame:
        """
        Идентифицирует статистические выбросы в указанной колонке,
        используя метод межквартильного размаха.
        """
        print(f"--- ANALYZING OUTLIERS FOR COLUMN: {column} ---")
        q1 = self.df[column].quantile(0.25)
        q3 = self.df[column].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = self.df[(self.df[column] < lower) | (self.df[column] > upper)]
        print(f"STATISTICS: Q1={q1:.4f}, Q3={q3:.4f}, IQR={iqr:.4f}")
        print(f"BOUNDS: Lower={lower:.4f}, Upper={upper:.4f}")
        print(f"RESULT: Found {len(outliers)} outlier rows.")
        return outliers

    def visualize_behavior(self) -> None:
        """
        Создает графики распределения длительности запросов и
        соотношения длины последовательности к уникальности API.
        """
        if self.df is None: return
        print("--- GENERATING BEHAVIOR VISUALIZATIONS ---")
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        sns.boxplot(ax=axes[0], x='classification', y='inter_api_access_duration(sec)', data=self.df)
        axes[0].set_title('API Access Duration by Class')
        axes[0].set_yscale('log')
        sns.scatterplot(ax=axes[1], x='sequence_length(count)', y='api_access_uniqueness',
                        hue='classification', data=self.df, alpha=0.5)
        axes[1].set_title('Sequence vs Uniqueness')
        sns.violinplot(ax=axes[2], x='classification', y='num_unique_apis', data=self.df)
        axes[2].set_title('Unique APIs Distribution')
        plt.tight_layout()
        plt.show()

    def plot_json_stats(self) -> None:
        """
        Визуализирует сложность графов вызовов на основе данных из JSON.
        """
        if not self.json_data: return
        print("--- GENERATING JSON METRICS VISUALIZATION ---")
        edge_counts = [len(item.get('call_graph', [])) for item in self.json_data]
        plt.figure(figsize=(10, 5))
        sns.histplot(edge_counts, bins=50, kde=True, color='teal')
        plt.title('Call Graph Complexity Distribution')
        plt.xlabel('Edge Count')
        plt.ylabel('Frequency')
        plt.show()

    def handle_missing_knn(self, n_neighbors: int = 5, is_test=False) -> None:
        """
        Заполняет пропущенные значения в числовых признаках с помощью
        алгоритма К-ближайших соседей.
        """
        if self.df is None: return
        print(f"--- STARTING KNN IMPUTATION (K={n_neighbors}, TEST_MODE={is_test}) ---")
        num_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        if 'classification' in num_cols: num_cols.remove('classification')
        data = self.df[num_cols].copy()
        if not is_test:
            scaled = self.std_scaler.fit_transform(data)
            self.knn_imputer.fit(scaled)
            imputed = self.knn_imputer.transform(scaled)
        else:
            scaled = self.std_scaler.transform(data)
            imputed = self.knn_imputer.transform(scaled)
        self.df[num_cols] = self.std_scaler.inverse_transform(imputed)
        null_count = self.df[num_cols].isnull().sum().sum()
        print(f"STATUS: Imputation finished. Remaining nulls: {null_count}")

    def encode_categorical(self) -> None:
        """
        Преобразует строковые категории в числовые векторы и применяет
        One-Hot кодирование для признаков окружения.
        """
        if self.df is None: return
        print("--- STARTING CATEGORICAL ENCODING ---")
        if 'classification' in self.df.columns:
            self.df['classification'] = self.label_encoder.fit_transform(self.df['classification'].astype(str))
            print(f"MAPPING: {dict(enumerate(self.label_encoder.classes_))}")
        target_cols = ['ip_type', 'source']
        self.df = pd.get_dummies(self.df, columns=[c for c in target_cols if c in self.df.columns], drop_first=True)
        self.feature_columns = [c for c in self.df.columns if c not in ['classification', '_id']]
        print(f"STATUS: Features defined. Total feature count: {len(self.feature_columns)}")

    def prepare_for_training(self, target_column: str = 'classification', test_size: float = 0.2):
        """
        Масштабирует данные, разделяет их на выборки и применяет RandomOverSampler
        для балансировки классов (поддерживает мультимодальные данные).
        """
        print("--- PREPARING TRAINING BUNDLE ---")
        # Extract sequences aligned with rows
        sequences = []
        for _, row in self.df.iterrows():
            _id = row.get('_id')
            call_graph = self.json_map.get(_id, [])
            sequences.append(self._get_node_sequence(call_graph))
        X_seq = np.array(sequences, dtype=np.int32)
        
        X_tab = self.df[self.feature_columns]
        y = self.df[target_column]
        
        # Split indices
        indices = np.arange(len(self.df))
        tr_idx, te_idx = train_test_split(indices, test_size=test_size, random_state=42, stratify=y)
        
        x_tr_tab = X_tab.iloc[tr_idx]
        x_te_tab = X_tab.iloc[te_idx]
        
        x_tr_seq = X_seq[tr_idx]
        x_te_seq = X_seq[te_idx]
        
        y_tr = y.iloc[tr_idx]
        y_te = y.iloc[te_idx]
        
        self.robust_scaler.fit(x_tr_tab)
        x_tr_tab_s = self.robust_scaler.transform(x_tr_tab)
        x_te_tab_s = self.robust_scaler.transform(x_te_tab)
        
        print(f"BEFORE OVERSAMPLING: {Counter(y_tr)}")
        # Combine tabular and sequence for oversampling
        from imblearn.over_sampling import RandomOverSampler
        ros = RandomOverSampler(random_state=42)
        
        num_tab_feats = x_tr_tab_s.shape[1]
        x_tr_combined = np.hstack([x_tr_tab_s, x_tr_seq])
        
        x_res_combined, y_res = ros.fit_resample(x_tr_combined, y_tr)
        
        x_tr_tab_res = x_res_combined[:, :num_tab_feats]
        x_tr_seq_res = x_res_combined[:, num_tab_feats:]
        
        print(f"AFTER OVERSAMPLING: {Counter(y_res)}")
        
        return {
            'X_train_tab': x_tr_tab_res,
            'X_train_seq': x_tr_seq_res,
            'X_test_tab': x_te_tab_s,
            'X_test_seq': x_te_seq,
            'y_train': y_res.values if hasattr(y_res, 'values') else y_res,
            'y_test': y_te.values if hasattr(y_te, 'values') else y_te
        }

    def prepare_test_data(self, test_csv_path: str, test_json_path: str):
        """
        Выполняет предобработку новых тестовых данных, обеспечивая
        совместимость признаков и последовательностей с обученной моделью.
        """
        print(f"--- PROCESSING EXTERNAL TEST FILE: {test_csv_path} ---")
        t_df = pd.read_csv(test_csv_path)
        if t_df.columns[0] in ['Unnamed: 0', '']: t_df = t_df.iloc[:, 1:]
        raw = t_df.copy()
        
        # Load external test JSON call graphs
        with open(test_json_path, 'r') as f:
            test_json_data = json.load(f)
        test_json_map = {item['_id']: item.get('call_graph', []) for item in test_json_data}
        
        # Preprocess test sequences
        test_sequences = []
        for _, row in t_df.iterrows():
            _id = row.get('_id')
            call_graph = test_json_map.get(_id, [])
            test_sequences.append(self._get_node_sequence(call_graph))
        X_test_seq = np.array(test_sequences, dtype=np.int32)
        
        self.df = t_df
        self.handle_missing_knn(is_test=True)
        self.df = pd.get_dummies(self.df, columns=[c for c in ['ip_type', 'source'] if c in self.df.columns], drop_first=True)
        for col in self.feature_columns:
            if col not in self.df.columns: self.df[col] = 0
        final_x = self.df[self.feature_columns]
        scaled_x = self.robust_scaler.transform(final_x)
        print("STATUS: Test data alignment complete.")
        return scaled_x, X_test_seq, raw
