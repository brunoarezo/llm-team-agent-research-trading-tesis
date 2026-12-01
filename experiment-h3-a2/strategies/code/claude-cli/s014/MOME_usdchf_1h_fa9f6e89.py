import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_periodo": (10, 40, "int"),
    "k_barras": (1, 8, "int"),
    "umbral_impulso": (0.5, 3.0, "float"),
    "vol_lookback": (50, 150, "int"),
    "n_hold": (2, 20, "int"),
}


def _atr(df, atr_periodo):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()
    return atr


def indicators(df, atr_periodo, k_barras, umbral_impulso, vol_lookback, n_hold):
    atr = _atr(df, atr_periodo)
    # ATR de barra ya cerrada: usamos el ATR calculado hasta la barra anterior
    # para no incluir la propia barra actual todavia en formacion en contextos
    # de backtest intrabar; aqui trabajamos con barras cerradas por diseno.
    impulso = (df["close"] - df["close"].shift(k_barras)) / atr

    rango = (df["high"] - df["low"]).replace(0, np.nan)
    posicion_cierre = (df["close"] - df["low"]) / rango

    vol_mediana = df["volume"].rolling(window=vol_lookback, min_periods=vol_lookback).median()
    vol_3barras = df["volume"].rolling(window=3, min_periods=3).sum()
    vol_mediana_3 = vol_mediana * 3

    minimo_previo_3 = df["low"].shift(1).rolling(window=3, min_periods=3).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["impulso_norm"] = impulso
    out["posicion_cierre"] = posicion_cierre
    out["vol_3barras"] = vol_3barras
    out["vol_mediana_3"] = vol_mediana_3
    out["minimo_previo_3"] = minimo_previo_3
    return out


def generate_signals(df, atr_periodo, k_barras, umbral_impulso, vol_lookback, n_hold):
    ind = indicators(df, atr_periodo, k_barras, umbral_impulso, vol_lookback, n_hold)

    cond_impulso = ind["impulso_norm"] > umbral_impulso
    cond_cierre_fuerte = ind["posicion_cierre"] > 0.66
    cond_volumen = ind["vol_3barras"] > ind["vol_mediana_3"]

    entries = (cond_impulso & cond_cierre_fuerte & cond_volumen).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    minimo_previo_arr = ind["minimo_previo_3"].to_numpy()
    close_arr = df["close"].to_numpy()

    for pos in entry_positions:
        stop_nivel = minimo_previo_arr[pos]
        limite_tiempo = min(pos + n_hold, n - 1)

        salida_pos = None
        # buscar la primera barra tras la entrada donde close cae bajo el stop
        # estructural, sin sobrepasar el limite de tiempo
        for j in range(pos + 1, limite_tiempo + 1):
            if not np.isnan(stop_nivel) and close_arr[j] < stop_nivel:
                salida_pos = j
                break
        if salida_pos is None:
            salida_pos = limite_tiempo

        exits.iloc[salida_pos] = True

    return entries, exits