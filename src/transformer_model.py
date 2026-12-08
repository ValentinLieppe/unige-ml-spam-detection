"""Custom Transformer Encoder Architecture for SMS Spam Classification (Keras / TensorFlow).

Implements the Deep Learning branch presented in Slides 11–18 and `ML_project.ipynb`:
- `InputAndPositionalEmbedding` (`IEPE`): Sums learned token embeddings (`ed = 32`)
  and learned positional embeddings over fixed-length sequences (`ml = 50`).
- `TransformerEncoderBlock` (`TL`): Multi-Head Self-Attention (`he = 2` or `4`, `key_dim = 32`)
  + residual LayerNormalization + 2-layer ReLU Feed-Forward Network (`hu = 32`)
  + residual LayerNormalization (`no2`).
- Classification head: `GlobalAveragePooling1D` -> `Dropout(0.1)` -> `Dense(20, 'relu')`
  -> `Dropout(0.1)` -> `Dense(2, 'softmax')`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class TransformerResult:
    """Evaluation summary for the trained Transformer Encoder classifier."""

    vocab_size: int
    maxlen: int
    best_epoch: int
    accuracy: float
    ham_f1: float
    spam_precision: float
    spam_recall: float
    spam_f1: float
    confusion_mat: np.ndarray


def build_transformer_classifier(
    vocab_size: int,
    maxlen: int = 50,
    embed_dim: int = 32,
    num_heads: int = 2,
    ff_dim: int = 32,
    dropout_rate: float = 0.1,
) -> Any:
    """Construct and compile the Keras Transformer Encoder model for binary SMS classification."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    class InputAndPositionalEmbedding(layers.Layer):
        """Token embedding + learned positional embedding (`IEPE` in the presentation)."""

        def __init__(self, ml: int, nw: int, ed: int, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.ie = layers.Embedding(input_dim=nw, output_dim=ed)
            self.pe = layers.Embedding(input_dim=ml, output_dim=ed)

        def call(self, x: Any) -> Any:
            seq_len = tf.shape(x)[-1]
            positions = tf.range(start=0, limit=seq_len, delta=1)
            return self.ie(x) + self.pe(positions)

    class TransformerEncoderBlock(layers.Layer):
        """Single Transformer Encoder block (`TL` in the presentation)."""

        def __init__(self, he: int, ed: int, hu: int, dr: float = 0.1, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.mha = layers.MultiHeadAttention(num_heads=he, key_dim=ed)
            self.dr1 = layers.Dropout(dr)
            self.no1 = layers.LayerNormalization(epsilon=1e-6)
            self.dls = keras.Sequential(
                [
                    layers.Dense(hu, activation="relu"),
                    layers.Dense(ed),
                ]
            )
            self.dr2 = layers.Dropout(dr)
            self.no2 = layers.LayerNormalization(epsilon=1e-6)

        def call(self, x: Any, training: bool | None = None) -> Any:
            attn_out = self.mha(x, x, training=training)
            attn_out = self.dr1(attn_out, training=training)
            out1 = self.no1(x + attn_out)
            ffn_out = self.dls(out1)
            ffn_out = self.dr2(ffn_out, training=training)
            return self.no2(out1 + ffn_out)

    inputs = layers.Input(shape=(maxlen,), name="token_ids")
    x = InputAndPositionalEmbedding(maxlen, vocab_size, embed_dim, name="iepe")(inputs)
    x = TransformerEncoderBlock(num_heads, embed_dim, ff_dim, dropout_rate, name="transformer_block")(x)
    x = layers.GlobalAveragePooling1D(name="global_avg_pool")(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(20, activation="relu", name="dense_head")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(2, activation="softmax", name="spam_probabilities")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="sms_spam_transformer")
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_and_evaluate_transformer(
    messages: np.ndarray,
    labels: np.ndarray,
    maxlen: int = 50,
    embed_dim: int = 32,
    num_heads: int = 2,
    ff_dim: int = 32,
    epochs: int = 10,
    batch_size: int = 32,
    test_size: float = 0.15,
    random_state: int = 42,
) -> TransformerResult:
    """Tokenize, pad to ``maxlen=50``, train Transformer with EarlyStopping, and evaluate."""
    from tensorflow import keras
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.preprocessing.text import Tokenizer

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        messages, labels, test_size=test_size, random_state=random_state, stratify=labels
    )
    X_tr_raw, X_val_raw, y_tr, y_val = train_test_split(
        X_train_raw, y_train, test_size=0.20, random_state=random_state, stratify=y_train
    )

    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(X_train_raw)
    vocab_size = len(tokenizer.word_index) + 1

    X_tr = keras.preprocessing.sequence.pad_sequences(
        tokenizer.texts_to_sequences(X_tr_raw), maxlen=maxlen
    )
    X_val = keras.preprocessing.sequence.pad_sequences(
        tokenizer.texts_to_sequences(X_val_raw), maxlen=maxlen
    )
    X_te = keras.preprocessing.sequence.pad_sequences(
        tokenizer.texts_to_sequences(X_test_raw), maxlen=maxlen
    )

    model = build_transformer_classifier(
        vocab_size=vocab_size,
        maxlen=maxlen,
        embed_dim=embed_dim,
        num_heads=num_heads,
        ff_dim=ff_dim,
    )

    early_stop = EarlyStopping(
        monitor="val_accuracy",
        mode="max",
        patience=5,
        restore_best_weights=True,
        verbose=1,
    )
    history = model.fit(
        X_tr,
        y_tr,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(X_val, y_val),
        callbacks=[early_stop],
        verbose=1,
    )

    best_epoch = int(np.argmax(history.history["val_accuracy"])) + 1
    y_pred = np.argmax(model.predict(X_te, verbose=0), axis=1)

    acc = float(accuracy_score(y_test, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, labels=[0, 1], zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    return TransformerResult(
        vocab_size=vocab_size,
        maxlen=maxlen,
        best_epoch=best_epoch,
        accuracy=acc,
        ham_f1=float(f1[0]),
        spam_precision=float(prec[1]),
        spam_recall=float(rec[1]),
        spam_f1=float(f1[1]),
        confusion_mat=cm,
    )
