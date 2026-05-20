"""
Модуль архитектур нейросетевых моделей для обнаружения аномалий NeuralIDOR.

Содержит:
1. TransformerAnomalyModel: Двухвходовая нейронная сеть, объединяющая табличные поведенческие
   признаки сессии и последовательность вызовов API с использованием механизма внимания Multi-Head Attention.
2. AutoencoderAnomalyModel: Полносвязный автокодировщик для поиска аномалий без учителя
   на основе ошибки реконструкции табличных признаков.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks


class TransformerAnomalyModel:
    """
    Класс реализации гибридной архитектуры Transformer + MLP для обнаружения аномалий (IDOR).
    
    Модель принимает на вход два источника данных (late fusion):
    1. Табличный вектор признаков сессии (через полносвязный слой Dense).
    2. Последовательность идентификаторов API-узлов (через слои Embedding и Transformer Encoder).
    
    Характеристики объединяются и передаются на финальную классификационную голову (MLP).
    """

    def __init__(
        self,
        tabular_shape: int,
        vocab_size: int,
        max_seq_len: int = 256,
        head_size=128,
        num_heads=4,
        ff_dim=128,
        num_transformer_blocks=4,
        mlp_units=[128],
        dropout=0.3,
        mlp_dropout=0.3,
    ):
        """
        Инициализация гиперпараметров модели и запуск процесса сборки архитектуры.

        Аргументы:
            tabular_shape (int): Размерность вектора табличных признаков.
            vocab_size (int): Размер словаря уникальных API-узлов.
            max_seq_len (int): Максимальная длина входной последовательности API-вызовов.
            head_size (int): Размерность проекции для одной головы внимания.
            num_heads (int): Количество параллельных голов внимания.
            ff_dim (int): Размерность скрытого слоя в Feed-Forward блоке трансформера.
            num_transformer_blocks (int): Количество последовательных блоков энкодера Transformer.
            mlp_units (list): Список размеров полносвязных слоев в классификационной голове.
            dropout (float): Доля выключаемых нейронов в блоках трансформера.
            mlp_dropout (float): Доля выключаемых нейронов в классификационной голове.
        """
        self.tabular_shape = tabular_shape
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.head_size = head_size
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.num_transformer_blocks = num_transformer_blocks
        self.mlp_units = mlp_units
        self.dropout = dropout
        self.mlp_dropout = mlp_dropout
        self.explain_model = None
        self.model = self._build_model()

    def _transformer_encoder(self, inputs, return_attention=False):
        """
        Создает один слой энкодера Transformer (Multi-Head Attention + LayerNorm + Feed Forward).

        Аргументы:
            inputs (tf.Tensor): Входной тензор скрытых представлений токенов.
            return_attention (bool): Флаг возврата матрицы весов внимания для интерпретируемости.

        Возвращает:
            tuple: (Выходной тензор слоя, тензор весов внимания или None)
        """
        if return_attention:
            x, att_scores = layers.MultiHeadAttention(
                key_dim=self.head_size, num_heads=self.num_heads, dropout=self.dropout
            )(inputs, inputs, return_attention_scores=True)
        else:
            x = layers.MultiHeadAttention(
                key_dim=self.head_size, num_heads=self.num_heads, dropout=self.dropout
            )(inputs, inputs)
            att_scores = None

        x = layers.Dropout(self.dropout)(x)
        res = x + inputs
        x = layers.LayerNormalization(epsilon=1e-6)(res)
        
        x = layers.Dense(self.ff_dim, activation="relu")(x)
        x = layers.Dropout(self.dropout)(x)
        x = layers.Dense(inputs.shape[-1])(x)
        res = x + res
        out = layers.LayerNormalization(epsilon=1e-6)(res)
        return out, att_scores

    def _build_model(self):
        """
        Сборка двухвходовой архитектуры Keras и создание дополнительной модели объяснения.

        Схема сборки:
        1. Вход табличных данных -> Dense -> Dropout.
        2. Вход последовательностей -> Embedding с поддержкой маскирования (mask_zero=True)
           -> N блоков TransformerEncoder -> GlobalAveragePooling1D.
        3. Объединение (Concatenation) -> Блоки Dense/Dropout -> Sigmoid классификатор.

        Возвращает:
            tf.keras.Model: Собранная и скомпилированная основная модель классификации.
        """
        print("--- ASSEMBLING HYBRID TRANSFORMER ARCHITECTURE ---")
        
        tab_inputs = layers.Input(shape=(self.tabular_shape,), name="tabular_inputs")
        tab_x = layers.Dense(self.ff_dim, activation="relu")(tab_inputs)
        tab_x = layers.Dropout(self.dropout)(tab_x)
        
        seq_inputs = layers.Input(shape=(self.max_seq_len,), dtype=tf.int32, name="sequence_inputs")
        
        seq_x = layers.Embedding(
            input_dim=self.vocab_size + 2,
            output_dim=self.head_size,
            mask_zero=True,
            name="node_embedding"
        )(seq_inputs)
        
        last_att_scores = None
        for i in range(self.num_transformer_blocks):
            is_last = (i == self.num_transformer_blocks - 1)
            seq_x, att_scores = self._transformer_encoder(seq_x, return_attention=is_last)
            if is_last:
                last_att_scores = att_scores
            
        seq_x = layers.GlobalAveragePooling1D()(seq_x)
        
        merged = layers.concatenate([tab_x, seq_x])
        
        x = merged
        for dim in self.mlp_units:
            x = layers.Dense(dim, activation="relu")(x)
            x = layers.Dropout(self.mlp_dropout)(x)
            
        outputs = layers.Dense(1, activation="sigmoid", name="classification_output")(x)
        
        model = models.Model(inputs=[tab_inputs, seq_inputs], outputs=outputs, name="Hybrid_Anomaly_Transformer")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-4),
            loss="binary_crossentropy",
            metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
        )
        print(model.summary())
        
        self.explain_model = models.Model(
            inputs=[tab_inputs, seq_inputs],
            outputs=[outputs, last_att_scores],
            name="Hybrid_Anomaly_Transformer_Explain"
        )
        
        return model

    def train(self, X_train_tab, X_train_seq, y_train, X_val_tab, X_val_seq, y_val, epochs=100, batch_size=32):
        """
        Запуск процедуры обучения с коллбэками для контроля переобучения и оптимизации шага сходимости.

        Использует:
        - ModelCheckpoint для сохранения лучшего состояния на диске.
        - ReduceLROnPlateau для автоматического снижения скорости обучения при плато валидационного лосса.
        - EarlyStopping для ранней остановки при прекращении улучшения валидационных метрик.

        Аргументы:
            X_train_tab (np.ndarray): Обучающий набор табличных признаков.
            X_train_seq (np.ndarray): Обучающий набор числовых последовательностей API.
            y_train (np.ndarray): Обучающие метки классов (0/1).
            X_val_tab (np.ndarray): Валидационный набор табличных признаков.
            X_val_seq (np.ndarray): Валидационный набор числовых последовательностей API.
            y_val (np.ndarray): Валидационные метки классов.
            epochs (int): Максимальное число эпох обучения.
            batch_size (int): Размер мини-батча.

        Возвращает:
            tf.keras.callbacks.History: История изменения метрик на обучении и валидации.
        """
        import os
        os.makedirs("models", exist_ok=True)
        print(
            f"--- STARTING TRAINING SESSION (EPOCHS={epochs}, BATCH={batch_size}) ---"
        )
        cbs = [
            callbacks.ModelCheckpoint(
                "models/best_model.keras", save_best_only=True, monitor="val_loss"
            ),
            callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7
            ),
            callbacks.EarlyStopping(
                monitor="val_loss", patience=10, restore_best_weights=True
            ),
        ]
        history = self.model.fit(
            [X_train_tab, X_train_seq],
            y_train,
            validation_data=([X_val_tab, X_val_seq], y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=cbs,
        )
        print("--- TRAINING SESSION COMPLETE ---")
        return history


class AutoencoderAnomalyModel:
    """
    Класс реализации полносвязного автоэнкодера (Unsupervised Autoencoder) для поиска аномалий.
    
    Модель обучается воссоздавать только нормальные профили поведения пользователей.
    Признаком аномалии (выброса) является высокая среднеквадратичная ошибка (MSE) реконструкции.
    """

    def __init__(self, input_dim: int, latent_dim: int = 4, dropout: float = 0.1):
        """
        Инициализация параметров автоэнкодера и сборка его структуры.

        Аргументы:
            input_dim (int): Размерность входного вектора табличных данных.
            latent_dim (int): Размерность латентного (сжатого) пространства.
            dropout (float): Коэффициент исключения нейронов для регуляризации.
        """
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.dropout = dropout
        self.threshold = None
        self.model = self._build_model()

    def _build_model(self):
        """
        Сборка симметричной сети Encoder-Decoder.

        Энкодер сжимает входную размерность через слои Dense (32 -> 16 -> latent_dim).
        Декодер пытается восстановить исходный вектор через слои Dense (16 -> 32 -> input_dim).

        Возвращает:
            tf.keras.Model: Скомпилированная модель автоэнкодера (оптимизатор Adam, функция потерь MSE).
        """
        inputs = layers.Input(shape=(self.input_dim,), name="ae_inputs")
        
        x = layers.Dense(32, activation="relu")(inputs)
        x = layers.Dropout(self.dropout)(x)
        x = layers.Dense(16, activation="relu")(x)
        x = layers.Dropout(self.dropout)(x)
        latent = layers.Dense(self.latent_dim, activation="relu", name="latent")(x)
        
        x = layers.Dense(16, activation="relu")(latent)
        x = layers.Dropout(self.dropout)(x)
        x = layers.Dense(32, activation="relu")(x)
        x = layers.Dropout(self.dropout)(x)
        outputs = layers.Dense(self.input_dim, activation="linear", name="ae_outputs")(x)
        
        model = models.Model(inputs=inputs, outputs=outputs, name="Tabular_Autoencoder")
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
        return model

    def fit(self, X_train_normal, X_val_normal, epochs=50, batch_size=32):
        """
        Обучение автоэнкодера воссоздавать исключительно нормальные сессии.
        
        Дополнительно рассчитывает порог аномальности (threshold) на основе 95-го
        процентиля ошибок воссоздания на тренировочном наборе.

        Аргументы:
            X_train_normal (np.ndarray): Тренировочная выборка с нормальным поведением.
            X_val_normal (np.ndarray): Валидационная выборка с нормальным поведением.
            epochs (int): Количество эпох обучения.
            batch_size (int): Размер батча.

        Возвращает:
            tf.keras.callbacks.History: История обучения.
        """
        print(f"--- TRAINING AUTOENCODER (EPOCHS={epochs}, BATCH={batch_size}) ---")
        history = self.model.fit(
            X_train_normal,
            X_train_normal,
            validation_data=(X_val_normal, X_val_normal),
            epochs=epochs,
            batch_size=batch_size,
            verbose=1
        )
        
        preds = self.model.predict(X_train_normal)
        mse = np.mean(np.square(X_train_normal - preds), axis=1)
        self.threshold = float(np.percentile(mse, 95))
        print(f"Autoencoder Reconstruction Error Threshold set to (95th percentile): {self.threshold:.6f}")
        return history

    def compute_reconstruction_error(self, X):
        """
        Вычисляет среднеквадратичную ошибку (MSE) между входами и реконструированными векторами.

        Аргументы:
            X (np.ndarray): Тензор признаков для оценки.

        Возвращает:
            np.ndarray: Вектор ошибок реконструкции для каждой строки.
        """
        preds = self.model.predict(X)
        return np.mean(np.square(X - preds), axis=1)

    def predict_anomalies(self, X):
        """
        Сравнивает ошибку реконструкции с установленным порогом для классификации выбросов.

        Аргументы:
            X (np.ndarray): Тензор признаков для классификации.

        Возвращает:
            np.ndarray: Бинарный вектор прогнозов (1 - аномалия, 0 - норма).
        """
        errors = self.compute_reconstruction_error(X)
        return (errors > self.threshold).astype(int)

