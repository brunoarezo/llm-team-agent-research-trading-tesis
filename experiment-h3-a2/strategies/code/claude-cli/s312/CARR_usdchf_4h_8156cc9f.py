import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (60, 200, "int"),
    "n_ret": (10, 40, "int"),
    "k_ret": (0.5, 2.5, "float"),
    "k_stop": (1.0, 3.5, "float"),
    "hold_max": (10, 60, "int"),
}


def _atr(df, periodo=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, n_tendencia, n_ret, k_ret, k_stop, hold_max):
    close = df["close"]
    volume = df["volume"]

    sma_tendencia = close.rolling(n_tendencia, min_periods=n_tendencia).mean()
    atr14 = _atr(df, 14)

    # Máximo de las N_ret barras previas (sin incluir la actual)
    max_prev_n = close.shift(1).rolling(n_ret, min_periods=n_ret).max()

    retroceso = max_prev_n - close
    retroceso_en_atr = retroceso / atr14

    vol_media_3 = volume.rolling(3, min_periods=3).mean()
    vol_media_20 = volume.rolling(20, min_periods=20).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["atr14"] = atr14
    out["max_prev_n"] = max_prev_n
    out["retroceso_en_atr"] = retroceso_en_atr
    out["vol_media_3"] = vol_media_3
    out["vol_media_20"] = vol_media_20
    out["tendencia_alcista"] = sma_tendencia < close
    out["retroceso_contenido"] = (retroceso_en_atr >= 0) & (retroceso_en_atr <= k_ret)
    out["actividad_decreciente"] = vol_media_3 < vol_media_20

    return out


def generate_signals(df, n_tendencia, n_ret, k_ret, k_stop, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_tendencia, n_ret, k_ret, k_stop, hold_max)

    condicion_entrada = (
        ind["tendencia_alcista"]
        & ind["retroceso_contenido"]
        & ind["actividad_decreciente"]
    ).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    max_prev_vals = ind["max_prev_n"].values
    atr_vals = ind["atr14"].values
    cond_vals = condicion_entrada.values

    in_position = False
    entry_price = np.nan
    objetivo = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            salida = False
            c = close_vals[i]
            if not np.isnan(objetivo) and c > objetivo:
                salida = True
            elif not np.isnan(atr_vals[i]) and c < entry_price - k_stop * atr_vals[i]:
                salida = True
            elif bars_in_trade >= hold_max:
                salida = True

            if salida:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                objetivo = np.nan
                bars_in_trade = 0
        else:
            if cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                objetivo = max_prev_vals[i]
                bars_in_trade = 0

    return entries, exits