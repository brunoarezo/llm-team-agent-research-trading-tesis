import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (80, 260, "int"),
    "ma_corta": (5, 25, "int"),
    "lookback_n": (10, 60, "int"),
    "pullback_max": (0.3, 2.5, "float"),
    "hold_bars": (5, 40, "int"),
}


def _atr(df, n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, ma_larga, ma_corta, lookback_n, pullback_max, hold_bars):
    close = df["close"]

    ma_larga_s = close.rolling(ma_larga, min_periods=ma_larga).mean()
    ma_corta_s = close.rolling(ma_corta, min_periods=ma_corta).mean()

    atr20 = _atr(df, 20)

    # Máximo de las lookback_n barras PREVIAS a la actual (excluye la barra actual)
    prev_max = df["high"].shift(1).rolling(lookback_n, min_periods=lookback_n).max()

    pullback = prev_max - close
    pullback_threshold = pullback_max * atr20

    estructura_activa = close > ma_larga_s
    debajo_ma_corta = close < ma_corta_s
    retroceso_somero = pullback < pullback_threshold

    out = pd.DataFrame(
        {
            "ma_larga": ma_larga_s,
            "ma_corta": ma_corta_s,
            "atr20": atr20,
            "prev_max": prev_max,
            "pullback": pullback,
            "pullback_threshold": pullback_threshold,
            "estructura_activa": estructura_activa.astype(float),
            "debajo_ma_corta": debajo_ma_corta.astype(float),
            "retroceso_somero": retroceso_somero.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_larga, ma_corta, lookback_n, pullback_max, hold_bars):
    ind = indicators(df, ma_larga, ma_corta, lookback_n, pullback_max, hold_bars)
    close = df["close"]

    estructura_activa = ind["estructura_activa"] > 0.5
    debajo_ma_corta = ind["debajo_ma_corta"] > 0.5
    retroceso_somero = ind["retroceso_somero"] > 0.5

    valid = (
        ind["ma_larga"].notna()
        & ind["ma_corta"].notna()
        & ind["prev_max"].notna()
        & ind["pullback_threshold"].notna()
    )

    entry_signal = estructura_activa & debajo_ma_corta & retroceso_somero & valid

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()
    ma_larga_arr = ind["ma_larga"].to_numpy()
    prev_max_arr = ind["prev_max"].to_numpy()
    entry_signal_arr = entry_signal.to_numpy()

    in_position = False
    bars_in_trade = 0
    ref_prev_max = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
                ref_prev_max = prev_max_arr[i]
        else:
            bars_in_trade += 1
            estructura_rota = (
                not np.isnan(ma_larga_arr[i]) and close_arr[i] < ma_larga_arr[i]
            )
            recupero_maximo = (
                not np.isnan(ref_prev_max) and close_arr[i] > ref_prev_max
            )
            tiempo_agotado = bars_in_trade >= hold_bars

            if estructura_rota or recupero_maximo or tiempo_agotado:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                ref_prev_max = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits