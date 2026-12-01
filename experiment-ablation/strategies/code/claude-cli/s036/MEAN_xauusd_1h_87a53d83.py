import pandas as pd
import numpy as np


PARAM_SPACE = {
    "lookback_sessions": (10, 40, "int"),   # nº de tramos previos usados como referencia de volatilidad/volumen
    "k_std": (0.2, 1.6, "float"),           # múltiplo de la desviación típica de tramo para disparar la entrada
    "hold_bars": (2, 12, "int"),            # nº de barras horarias que se mantiene la posición como máximo
}


def _session_hour_boundaries(df):
    """Devuelve el id de tramo de baja liquidez (21:00-01:00) al que pertenece cada barra.

    El tramo cruza medianoche, así que las barras 21-23h se etiquetan con la
    fecha del día en que empiezan, y las barras 00-01h con la fecha del día
    anterior (el mismo tramo que empezó la noche previa).
    """
    hour = df.index.hour
    date = df.index.normalize()

    seg_id = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    mask_late = hour >= 21
    mask_early = hour <= 1
    seg_id.loc[mask_late] = date[mask_late]
    seg_id.loc[mask_early] = date[mask_early] - pd.Timedelta(days=1)
    return seg_id


def _build_features(df, lookback_sessions, k_std):
    """Construye, por barra, los valores continuos del tramo de baja liquidez
    más reciente ya cerrado (sin usar información futura)."""
    seg_id = _session_hour_boundaries(df)

    work = df.copy()
    work["seg_id"] = seg_id
    seg_bars = work.dropna(subset=["seg_id"])

    def _agg(g):
        return pd.Series(
            {
                "seg_open": g["open"].iloc[0],
                "seg_close": g["close"].iloc[-1],
                "seg_volume": g["volume"].sum(),
                "end_time": g.index[-1],
            }
        )

    seg_stats = seg_bars.groupby("seg_id")[["open", "close", "volume"]].apply(_agg)
    seg_stats = seg_stats.sort_index()

    seg_stats["seg_return"] = seg_stats["seg_close"] / seg_stats["seg_open"] - 1.0

    # cierre justo antes de que empiece el tramo (barra de las 20:00 del mismo día del seg_id)
    ref_times = seg_stats.index + pd.Timedelta(hours=20)
    seg_stats["ref_close"] = df["close"].reindex(ref_times).values

    min_p = max(3, lookback_sessions // 2)
    seg_stats["seg_return_std_ref"] = (
        seg_stats["seg_return"].rolling(lookback_sessions, min_periods=min_p).std().shift(1)
    )
    seg_stats["seg_volume_median_ref"] = (
        seg_stats["seg_volume"].rolling(lookback_sessions, min_periods=min_p).median().shift(1)
    )
    seg_stats["entry_threshold"] = -k_std * seg_stats["seg_return_std_ref"]

    # la barra en la que se conoce el tramo completo y se podría entrar es la
    # primera barra siguiente al cierre del tramo (end_time + 1h)
    seg_stats["entry_time"] = seg_stats["end_time"] + pd.Timedelta(hours=1)
    seg_stats = seg_stats[seg_stats["entry_time"].isin(df.index)]

    cols = [
        "seg_return",
        "seg_return_std_ref",
        "entry_threshold",
        "seg_volume",
        "seg_volume_median_ref",
        "ref_close",
    ]
    raw = seg_stats.set_index("entry_time")[cols]

    is_signal_bar = pd.Series(df.index.isin(raw.index), index=df.index)

    full = raw.reindex(df.index)
    full[cols] = full[cols].ffill()
    full["is_signal_bar"] = is_signal_bar

    entry_condition = (
        full["is_signal_bar"]
        & (full["seg_return"] < full["entry_threshold"])
        & (full["seg_volume"] < full["seg_volume_median_ref"])
    )
    full["entry_condition"] = entry_condition.fillna(False)

    return full


def indicators(df, lookback_sessions, k_std, hold_bars):
    feats = _build_features(df, lookback_sessions, k_std)
    out = pd.DataFrame(index=df.index)
    out["seg_return"] = feats["seg_return"]
    out["seg_return_std_ref"] = feats["seg_return_std_ref"]
    out["entry_threshold"] = feats["entry_threshold"]
    out["seg_volume"] = feats["seg_volume"]
    out["seg_volume_median_ref"] = feats["seg_volume_median_ref"]
    out["ref_close"] = feats["ref_close"]
    return out


def generate_signals(df, lookback_sessions, k_std, hold_bars):
    feats = _build_features(df, lookback_sessions, k_std)

    n = len(df)
    close = df["close"].to_numpy()
    raw_entry = feats["entry_condition"].to_numpy()
    ref_close_arr = feats["ref_close"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    ref_close_at_entry = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            recovered = (
                not np.isnan(ref_close_at_entry) and close[i] >= ref_close_at_entry
            )
            if recovered or bars_held >= hold_bars:
                exits[i] = True
                in_position = False
                bars_held = 0
                ref_close_at_entry = np.nan
            continue

        if raw_entry[i]:
            entries[i] = True
            in_position = True
            bars_held = 0
            ref_close_at_entry = ref_close_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits