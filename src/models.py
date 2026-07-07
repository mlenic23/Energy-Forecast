from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from . import config

# Random Forest
def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> RandomForestRegressor:
    param_grid = {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [10, 20, 30, 50],
        "min_samples_leaf": [1, 2, 4, 8],
        "max_features": ["sqrt", "log2", 0.5],
    }
    base = RandomForestRegressor(n_jobs=-1, random_state=config.RANDOM_SEED)
    search = RandomizedSearchCV(
        base,
        param_distributions=param_grid,
        n_iter=20,
        cv=TimeSeriesSplit(n_splits=3),
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
        random_state=config.RANDOM_SEED,
        verbose=1,
    )
    search.fit(X_train, y_train)

    print(f"Najbolji hiperparametri: {search.best_params_}")
    print(f"Najbolji MAE (CV): {-search.best_score_:.1f} MW")

    return search.best_estimator_
    
# LSTM
def build_lstm(n_timesteps: int, n_features: int):
    import keras
    from keras import layers

    keras.utils.set_random_seed(config.RANDOM_SEED)

    model = keras.Sequential(
        [
            layers.Input(shape=(n_timesteps, n_features)),
            layers.LSTM(128, return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(64, return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(32),
            layers.Dropout(0.2),
            layers.Dense(16, activation="relu"),
            layers.Dense(1),
        ],
        name="LSTM_potrosnja",
    )
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model

def train_lstm(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 25,
    batch_size: int = 64,
    val_split: float = 0.1,
    verbose: int = 1,
):
    import keras

    early = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )
    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=val_split,
        shuffle=False,           
        callbacks=[early],
        verbose=verbose,
    )
    return history
