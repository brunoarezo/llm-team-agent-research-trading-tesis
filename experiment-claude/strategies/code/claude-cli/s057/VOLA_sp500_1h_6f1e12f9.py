import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (5, 40, "int"),        # ventana de Donchian para el minimo previo barrido
    "ma_long": (100, 300, "int"),   # media larga: filtro de regimen alcista de fondo
    "ma_short": (10, 60, "int"),    # media corta: gatillo de salida por recuperacion
    "hold_max": (10, 100, "int"),   # maximo de barras en la posicion
    "stop_atr": (1.0, 4.0, "float"),  # multiplo de ATR(20) para el stop
}


def indicators(df, don_n, ma_long, ma_short, hold_max, stop_atr):
    # Minimo de las don_n barras PREVIAS (excluye la barra actual)
    prior_low_min = df["low"].shift(1).rolling(don_n, min_periods=don_n).min()

    ma_long_s = df["close"].rolling(ma_long, min_periods=ma_long).mean()
    ma_short_s = df["close"].rolling(ma_short, min_periods=ma_short).mean()

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    out = pd.DataFrame(index=df.index)
    out["prior_low_min"] = prior_low_min
    out["ma_long"] = ma_long_s
    out["ma_short"] = ma_short_s
    out["atr20"] = atr20
    return out


def generate_signals(df, don_n, ma_long, ma_short, hold_max, stop_atr):
    ind = indicators(df, don_n, ma_long, ma_short, hold_max, stop_atr)

    close = df["close"].values
    low = df["low"].values
    plm = ind["prior_low_min"].values
    mal = ind["ma_long"].values
    mas = ind["ma_short"].values
    atr = ind["atr20"].values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if not np.isnan(plm[i]) and not np.isnan(mal[i]):
                swept = low[i] < plm[i]
                recovered = close[i] > plm[i]
                regime_up = close[i] > mal[i]
                if swept and recovered and regime_up:
                    entries.iloc[i] = True
                    in_position = True
                    entry_price = close[i]
                    entry_idx = i
        else:
            exit_signal = False

            if not np.isnan(mas[i]) and close[i] > mas[i]:
                exit_signal = True

            if (i - entry_idx) >= hold_max:
                exit_signal = True

            if not np.isnan(atr[i]) and close[i] < entry_price - stop_atr * atr[i]:
                exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_idx = -1

    return entries, exits