import pandas as pd
import numpy as np

# Constante interna (no parametrizable): número máximo de barras que se
# mantiene abierta una posición como salvaguarda si, por huecos de datos
# (fines de semana, festivos, caídas de feed), la barra de hora_salida no
# llega a materializarse. No es una señal de trading en sí, solo un failsafe.
MAX_BARS = 30

PARAM_SPACE = {
    "hora_entrada": (3, 9, "int"),
    "hora_salida": (7, 13, "int"),
    "ma_n": (5, 50, "int"),
    "atr_n": (5, 30, "int"),
    "vol_max": (1.0, 3.0, "float"),
}


def indicators(df, hora_entrada, hora_salida, ma_n, atr_n, vol_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(atr_n, min_periods=atr_n).mean()
    # Mediana móvil de 200 barras del ATR (solo pasado, ventana trailing).
    atr_median200 = atr.rolling(200, min_periods=atr_n).median()

    sma_close = close.rolling(ma_n, min_periods=ma_n).mean()

    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["atr_median200"] = atr_median200
    out["atr_ratio"] = atr / atr_median200
    out["sma_close"] = sma_close
    out["hora"] = hora
    out["es_barra_entrada"] = (hora == hora_entrada).astype(int)
    out["es_barra_salida"] = (hora == hora_salida).astype(int)
    return out


def generate_signals(df, hora_entrada, hora_salida, ma_n, atr_n, vol_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(atr_n, min_periods=atr_n).mean()
    atr_median200 = atr.rolling(200, min_periods=atr_n).median()

    sma_close = close.rolling(ma_n, min_periods=ma_n).mean()

    hora = pd.Series(df.index.hour, index=df.index)

    cond_hora_entrada = hora == hora_entrada
    cond_estructura = close > sma_close
    cond_vol = atr <= (vol_max * atr_median200)

    entries = (cond_hora_entrada & cond_estructura & cond_vol).fillna(False)

    cond_hora_salida = (hora == hora_salida).fillna(False)

    # Salida forzosa a los MAX_BARS de la última entrada, para el caso en
    # que la barra de hora_salida no aparezca (huecos de datos). Se calcula
    # con un forward-fill del índice de la última entrada: usa solo
    # información pasada, nunca futura.
    n = len(df)
    idx_arr = np.arange(n)
    entry_positions = np.where(entries.values, idx_arr, -1)
    last_entry_idx = pd.Series(entry_positions, index=df.index)
    last_entry_idx = last_entry_idx.replace(-1, np.nan).ffill()

    bars_since_entry = idx_arr - last_entry_idx.values
    forced_exit = last_entry_idx.notna().values & (bars_since_entry >= MAX_BARS)
    forced_exit = pd.Series(forced_exit, index=df.index)

    exits = (cond_hora_salida | forced_exit).fillna(False)

    return entries, exits