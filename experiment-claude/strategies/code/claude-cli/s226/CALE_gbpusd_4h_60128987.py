import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_objetivo": (0, 4, "int"),        # 0=lunes ... 4=viernes
    "lookback_dias": (2, 15, "int"),      # dias previos para medir debilidad de gbp
    "vol_n": (10, 40, "int"),             # barras para volatilidad realizada
    "k_vol_max": (1.0, 3.0, "float"),     # multiplo de la mediana de vol aceptado
    "stop_atr": (1.0, 4.0, "float"),      # multiplo de ATR20 para el stop
}

_BARS_PER_DAY = 6          # 4h -> 6 barras por dia de calendario (fijo por el timeframe)
_HOLD_BARS = 6             # salida incondicional a 1 dia completo de mercado (fijo, no tuneable)
_ATR_WINDOW = 20           # ventana ATR fija (el parametro libre es el multiplo, no la ventana)


def indicators(df, dia_objetivo, lookback_dias, vol_n, k_vol_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    lookback_bars = int(lookback_dias * _BARS_PER_DAY)

    # Retorno acumulado del cruce en los ultimos `lookback_dias` dias, usando solo pasado.
    ret_cum_lookback = close / close.shift(lookback_bars) - 1.0

    # Volatilidad realizada causal y su mediana de largo plazo (ventana atada a vol_n, sin parametro extra).
    returns = close.pct_change()
    realized_vol = returns.rolling(window=vol_n, min_periods=vol_n).std()
    long_window = int(vol_n * 10)
    vol_median_long = realized_vol.rolling(
        window=long_window, min_periods=max(vol_n * 3, 10)
    ).median()

    # ATR20 causal (usa el cierre previo, nunca el actual/futuro).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(window=_ATR_WINDOW, min_periods=_ATR_WINDOW).mean()

    # "Ultima barra del dia" sin mirar filas futuras: se calcula sumando la duracion fija
    # del propio timeframe (4h) al timestamp DE LA BARRA ACTUAL. Es aritmetica de calendario
    # sobre el indice de la propia barra (ya conocido al cerrarla), no un shift(-1) sobre datos
    # de otras filas ni una estadistica de toda la serie.
    idx = df.index
    next_ts_dow = (idx + pd.Timedelta(hours=4)).dayofweek
    is_last_bar_of_day = pd.Series(
        (next_ts_dow != idx.dayofweek).astype(float), index=idx
    )
    dayofweek = pd.Series(idx.dayofweek.astype(float), index=idx)

    out = pd.DataFrame(
        {
            "ret_cum_lookback": ret_cum_lookback,
            "realized_vol": realized_vol,
            "vol_median_long": vol_median_long,
            "atr20": atr20,
            "is_last_bar_of_day": is_last_bar_of_day,
            "dayofweek": dayofweek,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_objetivo, lookback_dias, vol_n, k_vol_max, stop_atr):
    ind = indicators(df, dia_objetivo, lookback_dias, vol_n, k_vol_max, stop_atr)

    dia_target = int(round(dia_objetivo))

    is_target_day = ind["dayofweek"] == float(dia_target)
    is_last = ind["is_last_bar_of_day"] > 0.5
    cond_ret_negativo = ind["ret_cum_lookback"] < 0.0
    cond_vol = ind["realized_vol"] <= (k_vol_max * ind["vol_median_long"])

    valid = (
        ind["ret_cum_lookback"].notna()
        & ind["realized_vol"].notna()
        & ind["vol_median_long"].notna()
        & ind["atr20"].notna()
    )

    candidate = is_target_day & is_last & cond_ret_negativo & cond_vol & valid

    n = len(df)
    close_vals = df["close"].to_numpy()
    atr_vals = ind["atr20"].to_numpy()
    candidate_vals = candidate.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            atr_at_entry = atr_vals[entry_idx]

            stop_hit = False
            if not np.isnan(atr_at_entry):
                open_loss = entry_price - close_vals[i]
                if open_loss > stop_atr * atr_at_entry:
                    stop_hit = True

            if stop_hit or bars_held >= _HOLD_BARS:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
            continue

        if candidate_vals[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s