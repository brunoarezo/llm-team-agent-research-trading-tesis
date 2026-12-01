import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 22, "int"),
    "n_barras_us": (2, 8, "int"),
    "umbral_ret": (0.3, 2.5, "float"),
    "ma_periodo": (10, 40, "int"),
    "hold_bars": (6, 16, "int"),
}


def indicators(df, hora_entrada, n_barras_us, umbral_ret, ma_periodo, hold_bars):
    close = df["close"]

    ret_1h = close.pct_change()
    ret_acum_us = close.pct_change(periods=n_barras_us)
    vol_120 = ret_1h.rolling(window=120, min_periods=120).std()
    ma = close.rolling(window=ma_periodo, min_periods=ma_periodo).mean()

    umbral_dinamico = umbral_ret * vol_120
    hora = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["ret_1h"] = ret_1h
    out["ret_acum_us"] = ret_acum_us
    out["vol_120"] = vol_120
    out["umbral_dinamico"] = umbral_dinamico
    out["ma"] = ma
    out["close_sobre_ma"] = close - ma
    out["hora"] = hora
    return out


def generate_signals(df, hora_entrada, n_barras_us, umbral_ret, ma_periodo, hold_bars):
    close = df["close"]
    ind = indicators(df, hora_entrada, n_barras_us, umbral_ret, ma_periodo, hold_bars)

    es_hora_entrada = ind["hora"] == hora_entrada

    condicion_fuerza = ind["ret_acum_us"] > ind["umbral_dinamico"]
    condicion_regimen = ind["close_sobre_ma"] > 0
    datos_validos = ind["vol_120"].notna() & ind["ma"].notna() & ind["ret_acum_us"].notna()

    entries = es_hora_entrada & condicion_fuerza & condicion_regimen & datos_validos
    entries = entries.fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.values]
    exit_positions = entry_positions + hold_bars

    exits = pd.Series(False, index=df.index)
    validas = exit_positions < n
    exit_idx_validos = exit_positions[validas]
    exits.iloc[exit_idx_validos] = True

    return entries, exits