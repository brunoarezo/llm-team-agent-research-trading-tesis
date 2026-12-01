import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entry": (8, 36, "int"),
    "k_imb": (0.0, 1.6, "float"),
    "j_exit": (4, 22, "int"),
    "hold_max": (15, 60, "int"),
    "w_flow": (10, 40, "int"),
}


def _operable_rolling(series, operable_mask, window, kind):
    # Toma solo las barras operables, retrocede una barra (excluye la actual)
    # y calcula el max/min rolling sobre esas barras operables previas.
    # Luego reindexa al índice completo propagando hacia delante (sin fuga
    # de información futura: el valor de una barra solo usa datos pasados).
    sub = series[operable_mask]
    shifted = sub.shift(1)
    if kind == "max":
        r = shifted.rolling(window, min_periods=window).max()
    else:
        r = shifted.rolling(window, min_periods=window).min()
    return r.reindex(series.index).ffill()


def indicators(df, n_entry, k_imb, j_exit, hold_max, w_flow):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    hour = df.index.hour
    operable = pd.Series(hour != 0, index=df.index)

    # Desequilibrio de participación: volumen firmado por el signo de la vela
    sign_vol = pd.Series(
        np.where(close.values > open_.values, volume.values,
                 np.where(close.values < open_.values, -volume.values, 0.0)),
        index=df.index,
    )
    vol_sum = volume.rolling(w_flow, min_periods=w_flow).sum()
    signed_sum = sign_vol.rolling(w_flow, min_periods=w_flow).sum()
    imb = (signed_sum / vol_sum).clip(-1.0, 1.0)

    # Media y desviación típica de imb sobre las 100 barras ANTERIORES a i
    mu_100 = imb.rolling(100, min_periods=100).mean().shift(1)
    sd_100 = imb.rolling(100, min_periods=100).std().shift(1)
    z_imb = (imb - mu_100) / sd_100

    # Techo/suelo de cierres sobre barras operables previas (sin la barra actual)
    close_channel_high = _operable_rolling(close, operable, n_entry, "max")
    close_channel_low = _operable_rolling(close, operable, j_exit, "min")

    # ATR14 causal estándar
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(
        {
            "imb": imb,
            "mu_100": mu_100,
            "sd_100": sd_100,
            "z_imb": z_imb,
            "close_channel_high": close_channel_high,
            "close_channel_low": close_channel_low,
            "atr14": atr14,
            "operable": operable.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_entry, k_imb, j_exit, hold_max, w_flow):
    ind = indicators(df, n_entry, k_imb, j_exit, hold_max, w_flow)

    close_v = df["close"].values
    operable_v = ind["operable"].values.astype(bool)
    z_v = ind["z_imb"].values
    sd_v = ind["sd_100"].values
    chigh_v = ind["close_channel_high"].values
    clow_v = ind["close_channel_low"].values
    atr_v = ind["atr14"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = None
    entry_atr = None
    hold_count = 0

    for i in range(n):
        if in_position:
            if operable_v[i]:
                hold_count += 1
                exit_signal = False

                if not np.isnan(clow_v[i]) and close_v[i] < clow_v[i]:
                    exit_signal = True

                if not exit_signal and entry_atr is not None and not np.isnan(entry_atr):
                    if close_v[i] <= entry_price - 2.5 * entry_atr:
                        exit_signal = True

                if not exit_signal and hold_count >= hold_max:
                    exit_signal = True

                if exit_signal:
                    exits[i] = True
                    in_position = False
                    entry_price = None
                    entry_atr = None
                    hold_count = 0
        else:
            if operable_v[i]:
                cond_breakout = (not np.isnan(chigh_v[i])) and close_v[i] > chigh_v[i]
                cond_z = (
                    not np.isnan(z_v[i])
                    and not np.isnan(sd_v[i])
                    and sd_v[i] > 0
                    and z_v[i] >= k_imb
                )
                if cond_breakout and cond_z:
                    entries[i] = True
                    in_position = True
                    entry_price = close_v[i]
                    entry_atr = atr_v[i]
                    hold_count = 0

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)