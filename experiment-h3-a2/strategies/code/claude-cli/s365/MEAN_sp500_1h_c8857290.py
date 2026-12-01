import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_seq": (3, 7, "int"),
    "ma_largo": (50, 250, "int"),
    "mult_atr": (0.3, 2.5, "float"),
    "hold_max": (3, 30, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _atr(df, periodo=20):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(periodo, min_periods=periodo).mean()
    return atr


def indicators(df, n_seq, ma_largo, mult_atr, hold_max, stop_atr):
    close = df["close"]

    ma_largo_s = close.rolling(ma_largo, min_periods=ma_largo).mean()
    atr20 = _atr(df, 20)

    # Conteo de cierres descendentes consecutivos (racha actual)
    down = (close < close.shift(1)).astype(int)
    # racha: se reinicia cuando down == 0
    grp = (down == 0).cumsum()
    streak = down.groupby(grp).cumsum()

    # Caída acumulada en los últimos n_seq pasos (close[i-n_seq] - close[i])
    caida_acumulada = close.shift(n_seq) - close

    # Máximo de las n_seq barras previas a la barra actual (para referencia de salida)
    max_prev_n = close.shift(1).rolling(n_seq, min_periods=n_seq).max()

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["ma_largo"] = ma_largo_s
    out["atr20"] = atr20
    out["streak_bajista"] = streak
    out["caida_acumulada"] = caida_acumulada
    out["umbral_caida"] = mult_atr * atr20
    out["max_prev_n"] = max_prev_n
    out["tendencia_intacta"] = close > ma_largo_s
    return out


def generate_signals(df, n_seq, ma_largo, mult_atr, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)

    ind = indicators(df, n_seq, ma_largo, mult_atr, hold_max, stop_atr)
    streak = ind["streak_bajista"]
    caida_acumulada = ind["caida_acumulada"]
    umbral_caida = ind["umbral_caida"]
    tendencia_intacta = ind["tendencia_intacta"]
    atr20 = ind["atr20"]
    max_prev_n = ind["max_prev_n"]

    cond_secuencia = streak >= n_seq
    cond_caida_significativa = caida_acumulada > umbral_caida
    cond_entrada_base = (
        cond_secuencia
        & tendencia_intacta
        & cond_caida_significativa
        & atr20.notna()
        & max_prev_n.notna()
        & tendencia_intacta.notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    cond_arr = cond_entrada_base.to_numpy()
    max_prev_n_arr = max_prev_n.to_numpy()
    atr20_arr = atr20.to_numpy()

    en_posicion = False
    barra_entrada = -1
    nivel_objetivo = np.nan
    nivel_stop = np.nan

    for i in range(n):
        if not en_posicion:
            if cond_arr[i]:
                entries.iloc[i] = True
                en_posicion = True
                barra_entrada = i
                nivel_objetivo = max_prev_n_arr[i]
                nivel_stop = low_arr[i] - stop_atr * atr20_arr[i]
        else:
            barras_transcurridas = i - barra_entrada
            salida_reversion = close_arr[i] > nivel_objetivo
            salida_tiempo = barras_transcurridas >= hold_max
            salida_stop = close_arr[i] < nivel_stop

            if salida_reversion or salida_tiempo or salida_stop:
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada = -1
                nivel_objetivo = np.nan
                nivel_stop = np.nan

    return entries, exits