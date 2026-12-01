import pandas as pd
import numpy as np

PARAM_SPACE = {
    "q": (0.5, 3.0, "float"),
    "n_sesiones": (10, 40, "int"),
    "m_barras": (2, 12, "int"),
    "s_atr": (0.5, 4.0, "float"),
}


def _hourly_return_at_close(df):
    # Retorno de la barra que cierra a la hora del cierre del contado
    # (última barra de 30min de cada sesión de este dataset intradía).
    return df["close"] / df["open"] - 1.0


def _atr(df, periodo):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, q, n_sesiones, m_barras, s_atr):
    hora = df.index.hour
    minuto = df.index.minute
    es_barra_cierre = (hora == 21) & (minuto == 30)

    ret_ultima_hora = _hourly_return_at_close(df)

    # Desviación típica de los retornos horarios de cierre en las últimas
    # n_sesiones ocasiones en que se observó esta misma barra (histórico,
    # sin usar información futura: cada punto solo mira hacia atrás).
    ret_en_cierre = ret_ultima_hora.where(es_barra_cierre)
    ret_en_cierre_hist = ret_en_cierre.ffill()
    std_hist = ret_en_cierre.dropna()
    std_rolling = std_hist.rolling(n_sesiones, min_periods=max(5, n_sesiones // 2)).std()
    std_rolling_full = std_rolling.reindex(df.index, method="ffill")

    atr20 = _atr(df, 20)

    midpoint_hundimiento = (df["open"] + df["close"]) / 2.0

    out = pd.DataFrame(index=df.index)
    out["es_barra_cierre"] = es_barra_cierre.astype(float)
    out["ret_ultima_hora"] = ret_ultima_hora
    out["std_hist_ret_cierre"] = std_rolling_full
    out["umbral_ret"] = -q * std_rolling_full
    out["atr20"] = atr20
    out["midpoint_hundimiento"] = midpoint_hundimiento
    out["stop_dist"] = s_atr * atr20
    return out


def generate_signals(df, q, n_sesiones, m_barras, s_atr):
    ind = indicators(df, q, n_sesiones, m_barras, s_atr)

    es_barra_cierre = ind["es_barra_cierre"] > 0.5
    condicion_hundimiento = ind["ret_ultima_hora"] <= ind["umbral_ret"]
    senal_cierre = es_barra_cierre & condicion_hundimiento & ind["std_hist_ret_cierre"].notna()

    # Entrada larga en la apertura de la barra siguiente al cierre.
    entries = senal_cierre.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = df["close"].to_numpy()
    low_arr = df["low"].to_numpy()
    midpoint_arr = ind["midpoint_hundimiento"].to_numpy()
    stop_dist_arr = ind["stop_dist"].to_numpy()

    for i in entry_idx:
        entry_price = close_arr[i]
        stop_dist = stop_dist_arr[i - 1] if i - 1 >= 0 else np.nan
        stop_level = entry_price - stop_dist if not np.isnan(stop_dist) else -np.inf
        midpoint = midpoint_arr[i - 1] if i - 1 >= 0 else np.nan

        limite_tiempo = min(i + m_barras, n - 1)
        salida_idx = limite_tiempo

        for j in range(i + 1, limite_tiempo + 1):
            # Stop de pérdida por ATR.
            if low_arr[j] <= stop_level:
                salida_idx = j
                break
            # Recuperación del punto medio del hundimiento.
            if not np.isnan(midpoint) and close_arr[j] >= midpoint:
                salida_idx = j
                break

        exits.iloc[salida_idx] = True

    return entries, exits