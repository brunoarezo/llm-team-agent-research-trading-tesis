import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_dias": (10, 80, "int"),
    "ret_min": (0.1, 1.2, "float"),
    "hold_bars": (1, 12, "int"),
    "stop_atr": (1.0, 3.5, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _hour_causal_rolling(series, hour, lookback_dias, func):
    """Para cada barra, aplica `func` sobre la ventana de las últimas
    `lookback_dias` ocurrencias PASADAS de la misma hora (excluye la barra
    actual). Resultado 100% causal."""
    tmp = pd.DataFrame({"val": series, "hour": hour})
    grp = tmp.groupby("hour")["val"]
    shifted = grp.shift(1)
    tmp["shifted"] = shifted
    result = tmp.groupby("hour")["shifted"].transform(
        lambda s: s.rolling(lookback_dias, min_periods=max(5, lookback_dias // 4)).apply(func, raw=True)
    )
    return result


def _hour_quartile_rank_causal(hour_hist_avg_vol, date, hour):
    """Rank percentil (0-1) de cada hora dentro del conjunto de 24 horas de
    SU PROPIO día, pero usando exclusivamente el corte transversal de horas
    ya calculado con el día ANTERIOR completo (shift de 1 día). Así nunca se
    usa información de horas futuras del mismo día."""
    df_tmp = pd.DataFrame({"val": hour_hist_avg_vol, "date": date, "hour": hour})
    pivot = df_tmp.pivot_table(index="date", columns="hour", values="val", aggfunc="mean")
    pivot = pivot.sort_index()
    rank_pct = pivot.rank(axis=1, pct=True, method="average")
    # Usamos el corte transversal del día anterior (ya cerrado por completo)
    rank_shifted = rank_pct.shift(1)
    stacked = rank_shifted.stack()
    idx = pd.MultiIndex.from_arrays([date.values, hour.values])
    out = stacked.reindex(idx).values
    return pd.Series(out, index=hour_hist_avg_vol.index)


def _compute_core(df, lookback_dias):
    hour = pd.Series(df.index.hour, index=df.index)
    date = pd.Series(df.index.normalize(), index=df.index)

    tr = _true_range(df)

    # Volumen histórico medio de la propia hora (excluye barra actual)
    hour_hist_avg_vol = _hour_causal_rolling(df["volume"], hour, lookback_dias, np.mean)

    # ATR(14) específico de barras de esa franja horaria (excluye barra actual)
    atr_hour = _hour_causal_rolling(tr, hour, 14, np.mean)

    # Percentil 40 histórico del volumen de la propia hora (excluye barra actual)
    def _p40(x):
        return np.nanpercentile(x, 40)

    vol_p40_thresh = _hour_causal_rolling(df["volume"], hour, lookback_dias, _p40)

    # Rank percentil de la hora dentro del día, usando el día anterior completo
    hour_quartile_rank = _hour_quartile_rank_causal(hour_hist_avg_vol, date, hour)

    ret_down = df["open"] - df["close"]  # positivo si hubo retroceso bajista
    ret_atr_ratio = ret_down / atr_hour.replace(0, np.nan)

    return {
        "hour": hour,
        "date": date,
        "atr_hour": atr_hour,
        "hour_hist_avg_vol": hour_hist_avg_vol,
        "vol_p40_thresh": vol_p40_thresh,
        "hour_quartile_rank": hour_quartile_rank,
        "ret_down": ret_down,
        "ret_atr_ratio": ret_atr_ratio,
    }


def indicators(df, lookback_dias, ret_min, hold_bars, stop_atr):
    core = _compute_core(df, lookback_dias)

    out = pd.DataFrame(index=df.index)
    out["atr_hour"] = core["atr_hour"]
    out["hour_hist_avg_vol"] = core["hour_hist_avg_vol"]
    out["vol_p40_thresh"] = core["vol_p40_thresh"]
    out["hour_quartile_rank"] = core["hour_quartile_rank"]
    out["ret_down"] = core["ret_down"]
    out["ret_atr_ratio"] = core["ret_atr_ratio"]
    out["ret_min_threshold"] = ret_min * core["atr_hour"]
    out["volume"] = df["volume"]
    return out


def generate_signals(df, lookback_dias, ret_min, hold_bars, stop_atr):
    core = _compute_core(df, lookback_dias)

    cond_quartile = core["hour_quartile_rank"] <= 0.25
    cond_retraceso = core["ret_down"] > (ret_min * core["atr_hour"])
    cond_vol_bajo = df["volume"] < core["vol_p40_thresh"]

    raw_entry = (cond_quartile & cond_retraceso & cond_vol_bajo).fillna(False).to_numpy()

    opens = df["open"].to_numpy()
    closes = df["close"].to_numpy()
    atr_hour = core["atr_hour"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_open = np.nan
    entry_close = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry[i] and not np.isnan(closes[i]):
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_open = opens[i]
                entry_close = closes[i]
                entry_atr = atr_hour[i] if not np.isnan(atr_hour[i]) else 0.0
        else:
            bars_held = i - entry_idx
            price = closes[i]

            cond_time = bars_held >= hold_bars
            cond_recover = price > entry_open
            cond_stop = (entry_atr > 0) and (price < entry_close - stop_atr * entry_atr)

            if cond_time or cond_recover or cond_stop:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_open = np.nan
                entry_close = np.nan
                entry_atr = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits