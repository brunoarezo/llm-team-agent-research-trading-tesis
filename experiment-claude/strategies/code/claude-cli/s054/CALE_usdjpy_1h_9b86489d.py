import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_bars": (2, 8, "int"),
    "k_entry": (1.0, 3.5, "float"),
    "trend_ma": (100, 300, "int"),
    "hold_bars": (4, 40, "int"),
    "k_exit": (0.3, 1.5, "float"),
}


def _friday_late_mask(index):
    # Barras del viernes en horario tarde de Nueva York (>=17:00 hora local del índice,
    # asumido en tiempo de mercado / broker). Usamos las últimas horas del día de viernes
    # como proxy de "cierre semanal forzado".
    dow = index.dayofweek  # Monday=0 ... Friday=4
    hour = index.hour
    return (dow == 4) & (hour >= 17)


def indicators(df, n_bars, k_entry, trend_ma, hold_bars, k_exit):
    close = df["close"]

    # Retorno acumulado de las ultimas n_bars barras (sin usar futuro)
    cum_ret = close.pct_change(n_bars)

    # Mascara de barras de viernes tarde
    friday_late = pd.Series(_friday_late_mask(df.index), index=df.index)

    # Desviacion tipica historica de ese retorno acumulado, calculada SOLO sobre
    # barras de la misma "hora de la semana" (viernes tarde), usando datos pasados:
    # tomamos la serie de cum_ret restringida a las barras de viernes-tarde, y
    # calculamos su desviacion movil de las ultimas 12 ocurrencias (12 semanas),
    # excluyendo la barra actual (shift(1)) para no mirar el propio valor.
    cum_ret_friday_only = cum_ret.where(friday_late)
    # rolling sobre la subserie ya filtrada (solo indices de viernes-tarde tienen valor);
    # ffill no se usa: dropna implicito al hacer rolling sobre serie con NaN intercalados
    # se resuelve calculando rolling std sobre los valores no nulos reindexados.
    friday_vals = cum_ret_friday_only.dropna()
    rolling_std_friday = friday_vals.rolling(window=12, min_periods=4).std().shift(1)
    # Reindexar de vuelta al indice completo (alineado, sin mirar futuro: shift(1) ya
    # asegura que el valor en una fecha de viernes usa solo semanas anteriores)
    hist_std = rolling_std_friday.reindex(df.index)
    # Propagar el ultimo valor conocido hacia adelante (solo pasado -> futuro, permitido)
    hist_std = hist_std.ffill()

    # Media movil de tendencia
    trend = close.rolling(window=trend_ma, min_periods=trend_ma).mean()

    # Umbral de anomalia (en unidades de retorno)
    anomaly_threshold = -k_entry * hist_std

    out = pd.DataFrame(index=df.index)
    out["cum_ret"] = cum_ret
    out["friday_late"] = friday_late.astype(float)
    out["hist_std_friday"] = hist_std
    out["anomaly_threshold"] = anomaly_threshold
    out["trend_ma"] = trend
    out["above_trend"] = (close > trend).astype(float)
    return out


def generate_signals(df, n_bars, k_entry, trend_ma, hold_bars, k_exit):
    close = df["close"]
    ind = indicators(df, n_bars, k_entry, trend_ma, hold_bars, k_exit)

    friday_late = ind["friday_late"] > 0.5
    cum_ret = ind["cum_ret"]
    anomaly_threshold = ind["anomaly_threshold"]
    above_trend = ind["above_trend"] > 0.5

    valid_cond = friday_late & cum_ret.notna() & anomaly_threshold.notna() & above_trend
    anomalous_drop = cum_ret < anomaly_threshold

    entries = valid_cond & anomalous_drop
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx_positions = np.flatnonzero(entries.values)

    for pos in entry_idx_positions:
        drop_magnitude = -cum_ret.iloc[pos]  # magnitud positiva de la caida del viernes
        entry_price = close.iloc[pos]
        recovery_target = entry_price + k_exit * drop_magnitude * entry_price

        exit_pos_by_time = pos + hold_bars
        exit_fired = False

        # Buscar salida anticipada por recuperacion, barra a barra, sin mirar futuro
        # (se recorre secuencialmente desde la barra siguiente a la entrada)
        scan_end = min(exit_pos_by_time, n - 1)
        for j in range(pos + 1, scan_end + 1):
            if close.iloc[j] >= recovery_target:
                exits.iloc[j] = True
                exit_fired = True
                break

        if not exit_fired:
            if exit_pos_by_time < n:
                exits.iloc[exit_pos_by_time] = True
            else:
                exits.iloc[n - 1] = True

    return entries, exits