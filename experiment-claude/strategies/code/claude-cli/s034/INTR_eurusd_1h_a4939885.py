import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (10, 15, "int"),          # hora UTC de apertura del solapamiento Londres-Nueva York
    "n_pre": (2, 8, "int"),                  # nº de barras que forman el bloque de arrastre previo
    "n_vol": (10, 60, "int"),                # ventana de referencia para la mediana de rango verdadero
    "hold_bars": (1, 6, "int"),              # barras que se mantiene la posición tras la entrada
    "ny_session_end_hour": (17, 22, "int"),  # hora UTC límite de la sesión de Nueva York (tope de salida)
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    return pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)


def indicators(df, hora_inicio, n_pre, n_vol, hold_bars, ny_session_end_hour):
    hour = df.index.hour
    entry_hour = (hora_inicio - 1) % 24

    tr = _true_range(df)

    # Bloque de n_pre barras que terminan en la barra actual (ya cerradas en el
    # instante de decisión, puesto que la entrada se ejecuta al cierre de esa barra).
    pre_block_return = df["close"] / df["close"].shift(n_pre) - 1.0
    pre_block_atr = tr.rolling(n_pre, min_periods=n_pre).mean()

    # Mediana de referencia del rango verdadero sobre las últimas n_vol barras
    # (incluye la barra actual, ya cerrada; no usa información futura).
    tr_median_ref = tr.rolling(n_vol, min_periods=n_vol).median()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["pre_block_return"] = pre_block_return
    out["pre_block_atr"] = pre_block_atr
    out["tr_median_ref"] = tr_median_ref
    out["is_entry_hour"] = pd.Series(hour == entry_hour, index=df.index)
    out["is_overlap_open_hour"] = pd.Series(hour == hora_inicio, index=df.index)
    return out


def generate_signals(df, hora_inicio, n_pre, n_vol, hold_bars, ny_session_end_hour):
    ind = indicators(df, hora_inicio, n_pre, n_vol, hold_bars, ny_session_end_hour)

    cond = (
        ind["is_entry_hour"]
        & (ind["pre_block_return"] > 0)
        & (ind["pre_block_atr"] > ind["tr_median_ref"])
    ).fillna(False)

    entries = cond.astype(bool)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    if n == 0 or not entries.any():
        return entries, exits

    hour_vals = df.index.hour.to_numpy()
    day_vals = df.index.normalize().to_numpy()
    positions = np.arange(n)

    entry_positions = np.where(entries.to_numpy())[0]

    for i in entry_positions:
        same_day_mask = day_vals == day_vals[i]
        same_day_positions = positions[same_day_mask]
        last_day_pos = same_day_positions.max()

        ny_positions = same_day_positions[
            hour_vals[same_day_positions] <= ny_session_end_hour
        ]
        last_ny_pos = ny_positions.max() if len(ny_positions) > 0 else last_day_pos

        cap_pos = min(last_ny_pos, last_day_pos)
        exit_pos = min(i + hold_bars, cap_pos)
        exits.iloc[exit_pos] = True

    return entries, exits