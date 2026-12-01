import pandas as pd
import numpy as np

# Hora local (aproximada, hora del mercado) de cierre de la sesión regular
# del Nasdaq. Es una constante de calendario del exchange, no un dato
# derivado de la serie, así que no introduce información futura.
SESSION_CLOSE_HOUR = 16

PARAM_SPACE = {
    "horas_cierre": (1, 5, "int"),        # ventana de horas antes del cierre del viernes
    "ma_n": (5, 30, "int"),               # periodo de la media móvil de referencia
    "hold_bars": (2, 20, "int"),          # barras que se mantiene la posición
    "tp_atr": (0.5, 4.0, "float"),        # take profit en múltiplos de ATR
    "umbral_semana": (-0.05, 0.02, "float"),  # umbral de retorno semanal para considerar "semana débil"
}


def _semana_id(index):
    # Semana calendario Lunes-Domingo, robusta a cambios de año.
    return index.to_period("W-SUN")


def indicators(df, horas_cierre, ma_n, hold_bars, tp_atr, umbral_semana):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    weekday = pd.Series(df.index.weekday, index=df.index)  # Lunes=0 ... Viernes=4
    week_id = _semana_id(df.index)

    # Cierre del lunes de la semana en curso: solo usa barras ya ocurridas
    # (el lunes siempre es anterior al viernes dentro de la misma semana),
    # propagado hacia adelante sin usar información futura (ffill, no bfill).
    cierre_lunes_raw = close.where(weekday == 0)
    cierre_lunes = cierre_lunes_raw.groupby(week_id).ffill()

    retorno_semanal = close / cierre_lunes - 1.0

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    # Horas hasta el cierre de sesión calculadas SOLO a partir de la marca de
    # tiempo propia de la barra (hora/minuto de su timestamp), asumiendo
    # barras horarias y hora local de cierre fija (SESSION_CLOSE_HOUR).
    # No depende de ver el resto de barras del día ni de ninguna barra futura.
    hora_local = df.index.hour + df.index.minute / 60.0
    horas_a_cierre = SESSION_CLOSE_HOUR - hora_local - 1.0

    dist_ma = close - ma

    out = pd.DataFrame(
        {
            "weekday": weekday,
            "retorno_semanal": retorno_semanal,
            "ma": ma,
            "dist_ma": dist_ma,
            "atr14": atr14,
            "horas_a_cierre": horas_a_cierre,
        },
        index=df.index,
    )
    return out


def generate_signals(df, horas_cierre, ma_n, hold_bars, tp_atr, umbral_semana):
    ind = indicators(df, horas_cierre, ma_n, hold_bars, tp_atr, umbral_semana)

    close = df["close"].values
    weekday = ind["weekday"].values
    retorno_semanal = ind["retorno_semanal"]
    ma = ind["ma"]
    atr14 = ind["atr14"]
    horas_a_cierre = ind["horas_a_cierre"].values

    condicion_valida = retorno_semanal.notna() & ma.notna() & atr14.notna()

    entry_cond = (
        (weekday == 4)
        & (horas_a_cierre >= 0)
        & (horas_a_cierre <= horas_cierre)
        & (retorno_semanal.values < umbral_semana)
        & (close < ma.values)
        & condicion_valida.values
    )

    atr_vals = atr14.values
    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            gain = close[i] - entry_price
            tp_hit = (not np.isnan(entry_atr)) and entry_atr > 0 and gain > tp_atr * entry_atr
            time_hit = bars_in_pos >= hold_bars
            if tp_hit or time_hit:
                exits[i] = True
                in_position = False
                bars_in_pos = 0
                entry_price = np.nan
                entry_atr = np.nan
                continue  # no reabrir en la misma barra en que se cierra

        if (not in_position) and entry_cond[i]:
            entries[i] = True
            in_position = True
            bars_in_pos = 0
            entry_price = close[i]
            entry_atr = atr_vals[i]

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)