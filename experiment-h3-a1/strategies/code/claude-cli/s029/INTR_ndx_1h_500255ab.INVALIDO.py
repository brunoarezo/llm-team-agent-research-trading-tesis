import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_z": (0.2, 2.5, "float"),
    "v_mult": (1.0, 3.0, "float"),
    "vol_len": (10, 60, "int"),
    "take_k": (0.5, 4.0, "float"),
    "stop_k": (0.5, 4.0, "float"),
}


def _session_key(df):
    # una clave por día natural; agrupa las barras horarias en sesiones
    return df.index.normalize()


def indicators(df, entry_z, v_mult, vol_len, take_k, stop_k):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    grp = _session_key(df)
    grp_series = pd.Series(grp, index=df.index)

    is_first = ~grp_series.duplicated(keep="first")
    is_last = ~grp_series.duplicated(keep="last")

    # open de la sesión: valor conocido desde la primera barra del día,
    # por lo tanto disponible sin look-ahead en la última barra de ese mismo día
    session_open = open_.groupby(grp).transform("first")
    r_day_full = (close - session_open) / session_open

    # series "compactas": solo un valor por sesión, en la barra de cierre
    r_at_close = r_day_full.where(is_last)
    vol_at_close = volume.where(is_last)

    r_compact = r_at_close.dropna()
    vol_compact = vol_at_close.dropna()

    min_p = max(3, int(vol_len) // 2)

    # desviación típica / media histórica, calculadas SOLO con sesiones
    # anteriores (shift(1)) para no usar el propio dato del día que se evalúa
    r_std_hist_compact = r_compact.shift(1).rolling(int(vol_len), min_periods=min_p).std()
    vol_mean_hist_compact = vol_compact.shift(1).rolling(int(vol_len), min_periods=min_p).mean()

    r_std_hist = r_std_hist_compact.reindex(df.index)
    vol_mean_hist = vol_mean_hist_compact.reindex(df.index)

    r_norm = r_at_close / r_std_hist.replace(0.0, np.nan)
    vol_ratio = vol_at_close / vol_mean_hist.replace(0.0, np.nan)

    bar_range = (high - low).replace(0.0, np.nan)
    absorption_frac = (close - low) / bar_range

    hourly_ret = close.pct_change()
    hourly_vol = hourly_ret.shift(1).rolling(int(vol_len), min_periods=min_p).std()

    out = pd.DataFrame(index=df.index)
    out["is_session_first"] = is_first
    out["is_session_last"] = is_last
    out["session_return"] = r_day_full
    out["r_norm"] = r_norm
    out["vol_ratio"] = vol_ratio
    out["absorption_frac"] = absorption_frac
    out["hourly_vol"] = hourly_vol
    return out


def generate_signals(df, entry_z, v_mult, vol_len, take_k, stop_k):
    ind = indicators(df, entry_z, v_mult, vol_len, take_k, stop_k)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    is_first = ind["is_session_first"]
    is_last = ind["is_session_last"]
    r_norm = ind["r_norm"]
    vol_ratio = ind["vol_ratio"]
    absorption_frac = ind["absorption_frac"]
    hourly_vol = ind["hourly_vol"]

    cond_a = (r_norm < -entry_z).fillna(False)          # día vendedor extremo
    cond_b = (vol_ratio > v_mult).fillna(False)          # desequilibrio ejecutándose
    cond_c = (absorption_frac > 0.05).fillna(False)      # ya hay absorción dentro de la barra

    raw_entry = (
        is_last
        & cond_a
        & cond_b
        & cond_c
        & hourly_vol.notna()
        & (hourly_vol > 0)
    )

    n = len(df)
    idx = df.index

    close_v = close.to_numpy()
    high_v = high.to_numpy()
    low_v = low.to_numpy()
    hourly_vol_v = hourly_vol.to_numpy()
    raw_entry_v = raw_entry.to_numpy()
    is_last_v = is_last.to_numpy()
    is_first_v = is_first.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    i = 0
    while i < n:
        if raw_entry_v[i]:
            start = i + 1
            if start < n and is_first_v[start]:
                # localizar la última barra de la sesión siguiente
                end = start
                while end < n and not is_last_v[end]:
                    end += 1

                if end < n:
                    entry_price = close_v[i]
                    vol_h = hourly_vol_v[i]
                    take_level = entry_price * (1.0 + take_k * vol_h)
                    stop_level = entry_price * (1.0 - stop_k * vol_h)

                    exit_pos = end  # por defecto: cierre de la primera... /
                    # última barra de la sesión siguiente si nada dispara antes
                    for j in range(start, end + 1):
                        if low_v[j] <= stop_level:
                            exit_pos = j
                            break
                        if high_v[j] >= take_level:
                            exit_pos = j
                            break
                        if j == end:
                            exit_pos = j
                            break

                    entries[i] = True
                    exits[exit_pos] = True
                    i = exit_pos + 1
                    continue
        i += 1

    entries_s = pd.Series(entries, index=idx, dtype=bool)
    exits_s = pd.Series(exits, index=idx, dtype=bool)
    return entries_s, exits_s