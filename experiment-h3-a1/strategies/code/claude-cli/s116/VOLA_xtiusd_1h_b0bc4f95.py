import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constantes fijas (no son hiperparámetros optimizables): definen la ventana
# horaria del cierre del pit americano y umbrales secundarios que acompañan
# a los 5 parámetros libres declarados en PARAM_SPACE.
# ---------------------------------------------------------------------------
H_START = 17          # hora de cierre de barra, inicio de la ventana de pit close
H_END = 21            # hora de cierre de barra, fin de la ventana (inclusive)
VOL_N = 20            # nº de ocurrencias previas de la misma hora para el volumen normal
CONTR_MULT = 0.8      # umbral de contracción de rango para la salida
CLOSE_POS_THRESH = 0.17  # tolerancia de cierre respecto al punto medio del rango

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_mult": (1.2, 3.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "ma_n": (10, 60, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, atr_n, exp_mult, vol_mult, ma_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    prev_close = close.shift(1)

    # --- rango verdadero (TR) y ATR calculado SOLO con barras previas ------
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR_t = media de TR en las atr_n barras anteriores a t (no incluye t)
    atr = tr.shift(1).rolling(atr_n, min_periods=atr_n).mean()

    # --- posición del cierre dentro del rango de la propia barra -----------
    mid = (high + low) / 2.0
    rng = (high - low)
    close_pos = (close - mid).abs() / rng.replace(0.0, np.nan)

    # --- expansión de rango ---------------------------------------------
    expansion_ratio = tr / atr.replace(0.0, np.nan)

    # --- hora de cierre de la barra ---------------------------------------
    hour = pd.Series(df.index.hour, index=df.index)

    # --- volumen normal para esa misma hora, usando solo barras previas ----
    vol_hour_avg = (
        volume.groupby(hour)
        .apply(lambda s: s.shift(1).rolling(VOL_N, min_periods=VOL_N).mean())
    )
    # apply con groupby puede devolver un índice con nivel extra; realineamos
    vol_hour_avg = vol_hour_avg.reset_index(level=0, drop=True).reindex(df.index)

    vol_ratio = volume / vol_hour_avg.replace(0.0, np.nan)

    # --- media móvil de referencia -----------------------------------------
    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "mid": mid,
            "rng": rng,
            "close_pos": close_pos,
            "expansion_ratio": expansion_ratio,
            "hour": hour,
            "vol_hour_avg": vol_hour_avg,
            "vol_ratio": vol_ratio,
            "ma": ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, exp_mult, vol_mult, ma_n, hold_max):
    ind = indicators(df, atr_n, exp_mult, vol_mult, ma_n, hold_max)
    close = df["close"]

    cond_hour = (ind["hour"] >= H_START) & (ind["hour"] <= H_END)
    cond_expand = ind["expansion_ratio"] > exp_mult
    cond_center = ind["close_pos"] < CLOSE_POS_THRESH
    cond_vol = ind["vol_ratio"] > vol_mult
    cond_below_ma = close < ind["ma"]

    raw_entry = (
        cond_hour
        & cond_expand
        & cond_center
        & cond_vol
        & cond_below_ma
    ).fillna(False)

    tr = ind["tr"]
    atr = ind["atr"]
    ma = ind["ma"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    raw_entry_vals = raw_entry.to_numpy()
    close_vals = close.to_numpy()
    ma_vals = ma.to_numpy()
    tr_vals = tr.to_numpy()
    atr_vals = atr.to_numpy()

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_now = False

            ma_i = ma_vals[i]
            if not np.isnan(ma_i) and close_vals[i] > ma_i:
                exit_now = True

            atr_i = atr_vals[i]
            tr_i = tr_vals[i]
            if not np.isnan(atr_i) and not np.isnan(tr_i) and tr_i < CONTR_MULT * atr_i:
                exit_now = True

            if bars_in_pos >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False

    return entries, exits