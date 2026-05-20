import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks


class TransformerAnomalyModel:
    """
    Класс TransformerAnomalyModel реализует гибридную архитектуру Transformer + MLP
    для обнаружения аномалий (IDOR) на основе последовательности вызовов API и поведения.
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
        Инициализация гиперпараметров модели и запуск процесса сборки.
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
        Внутренний слой энкодера: Attention, Dropout, LayerNorm и Dense FFN блоки.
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
        
        # Position-wise Feed Forward Network (Dense layers support masking natively)
        x = layers.Dense(self.ff_dim, activation="relu")(x)
        x = layers.Dropout(self.dropout)(x)
        x = layers.Dense(inputs.shape[-1])(x)
        res = x + res
        out = layers.LayerNormalization(epsilon=1e-6)(res)
        return out, att_scores

    def _build_model(self):
        """
        Сборка двухвходового графа нейронной сети Keras (late fusion) и компиляция с Adam.
        """
        print("--- ASSEMBLING HYBRID TRANSFORMER ARCHITECTURE ---")
        
        # 1. Tabular input pipeline
        tab_inputs = layers.Input(shape=(self.tabular_shape,), name="tabular_inputs")
        tab_x = layers.Dense(self.ff_dim, activation="relu")(tab_inputs)
        tab_x = layers.Dropout(self.dropout)(tab_x)
        
        # 2. Sequence (Call Graph API Node IDs) input pipeline
        seq_inputs = layers.Input(shape=(self.max_seq_len,), dtype=tf.int32, name="sequence_inputs")
        
        # Embedding layer (vocab size + 2 for PAD and UNK)
        # mask_zero=True allows downstream layers to ignore padding tokens
        seq_x = layers.Embedding(
            input_dim=self.vocab_size + 2,
            output_dim=self.head_size,
            mask_zero=True,
            name="node_embedding"
        )(seq_inputs)
        
        # Pass through Transformer encoder blocks
        last_att_scores = None
        for i in range(self.num_transformer_blocks):
            is_last = (i == self.num_transformer_blocks - 1)
            seq_x, att_scores = self._transformer_encoder(seq_x, return_attention=is_last)
            if is_last:
                last_att_scores = att_scores
            
        # Pool the sequence tokens to a single vector
        seq_x = layers.GlobalAveragePooling1D()(seq_x)
        
        # 3. Late Fusion: Combine features from tabular and sequence networks
        merged = layers.concatenate([tab_x, seq_x])
        
        # Dense classification head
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
        
        # Build explainability model sharing inputs and weights
        self.explain_model = models.Model(
            inputs=[tab_inputs, seq_inputs],
            outputs=[outputs, last_att_scores],
            name="Hybrid_Anomaly_Transformer_Explain"
        )
        
        return model

    def train(self, X_train_tab, X_train_seq, y_train, X_val_tab, X_val_seq, y_val, epochs=100, batch_size=32):
        """
        Запуск процесса обучения с мониторингом валидационных метрик
        и сохранением лучших весов.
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
    Класс AutoencoderAnomalyModel реализует полносвязный автоэнкодер (unsupervised)
    для обнаружения аномалий на основе ошибки реконструкции табличных признаков.
    """

    def __init__(self, input_dim: int, latent_dim: int = 4, dropout: float = 0.1):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.dropout = dropout
        self.threshold = None
        self.model = self._build_model()

    def _build_model(self):
        inputs = layers.Input(shape=(self.input_dim,), name="ae_inputs")
        
        # Encoder
        x = layers.Dense(32, activation="relu")(inputs)
        x = layers.Dropout(self.dropout)(x)
        x = layers.Dense(16, activation="relu")(x)
        x = layers.Dropout(self.dropout)(x)
        latent = layers.Dense(self.latent_dim, activation="relu", name="latent")(x)
        
        # Decoder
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
        Обучает автоэнкодер реконструировать ТОЛЬКО нормальные сессии.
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
        
        # Compute threshold based on reconstruction error of training normal samples (95th percentile)
        preds = self.model.predict(X_train_normal)
        mse = np.mean(np.square(X_train_normal - preds), axis=1)
        self.threshold = float(np.percentile(mse, 95))
        print(f"Autoencoder Reconstruction Error Threshold set to (95th percentile): {self.threshold:.6f}")
        return history

    def compute_reconstruction_error(self, X):
        preds = self.model.predict(X)
        return np.mean(np.square(X - preds), axis=1)

    def predict_anomalies(self, X):
        errors = self.compute_reconstruction_error(X)
        return (errors > self.threshold).astype(int)
