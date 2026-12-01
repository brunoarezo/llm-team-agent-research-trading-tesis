"""Persistencia de lo que produce una sesión.

Fuente: bibliografía/diagrama-y-especificaciones-team-agent.md §6 y
decisions/0017 (estampado de `config_sha` en cada fila).

QUÉ SE GUARDA Y POR QUÉ
    El código de cada estrategia va a un `.py` propio y no a una columna de
    texto: así es ejecutable sin deserializar, versionable, y se puede abrir en
    un editor para entender qué hizo el modelo. La metadata y las métricas van a
    `experiment.db`, que es queryable; las series de retornos y operaciones, a
    parquet.

    Se guardan **todas** las estrategias, no solo las aprobadas. Dónde y por qué
    cae cada idea es el dato que permite comparar equipos: un modelo que falla
    al escribir código y otro que falla al producir robustez son diferencias
    distintas, y ambas se pierden si solo se registran los éxitos.

CONFIG_SHA EN CADA FILA
    Es lo que hace visible en los datos una relajación de umbrales a mitad de
    experimento. Sin él, la relajación quedaría solo en el historial de git y
    no en los resultados.
"""

from __future__ import annotations

import dataclasses
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from team_agent.persistence.parquet_io import write_returns, write_trades


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_strategy_code(
    strategy_id: str, team: str, source: str, experiment_dir: str | Path,
    session_num: int | None = None,
) -> str:
    """Escribe el código como `.py` ejecutable y devuelve su ruta relativa.

    Se organiza por equipo y sesión. Con todo plano, treinta y siete ficheros
    de cinco corridas distintas quedaban en un único directorio sin forma de
    saber cuál venía de dónde (decisions/0040).
    """
    carpeta = Path(experiment_dir) / "strategies" / "code" / team
    if session_num is not None:
        carpeta = carpeta / f"s{session_num:03d}"
    destino = carpeta / f"{strategy_id}.py"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(source, encoding="utf-8")
    return str(destino.relative_to(Path(experiment_dir)))


def save_ideas_pendientes(
    conn: sqlite3.Connection, team: str, session_num: int, session_date: str,
    ideas: list, firma_de,
) -> None:
    """Anota las ideas EN CUANTO existen, antes de procesarlas.

    Producir veinte ideas cuesta ~25 minutos y decenas de miles de tokens. Si
    la sesión cae después, sin esto se pierden enteras y hay que volver a
    generarlas —y serían otras, porque la temperatura no es cero—.

    Guardadas, una sesión interrumpida se puede retomar desde el procesamiento.
    """
    for idea in ideas:
        conn.execute(
            """INSERT OR REPLACE INTO ideas (id, team, session_num, session_date,
               title, description, source, source_type, strategy_type, signature,
               similar_to_vetoed, status, payload)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                f"idea_{team}_{session_num}_{firma_de(idea)[:24]}",
                team, session_num, session_date, idea.name, idea.rationale,
                idea.source, "llm" if "self" in idea.source.lower() else "web",
                idea.type, firma_de(idea), 0, "PENDING",
                idea.model_dump_json(),
            ),
        )
    conn.commit()


def save_idea(
    conn: sqlite3.Connection,
    idea_id: str,
    team: str,
    session_num: int,
    session_date: str,
    idea,
    signature: str,
    similar_to_vetoed: bool,
    status: str,
    strategy_id: str | None = None,
    rejection_reason: str | None = None,
) -> None:
    conn.execute(
        """INSERT INTO ideas (id, team, session_num, session_date, title, description,
           source, source_type, strategy_type, signature, similar_to_vetoed, status,
           rejection_reason, strategy_id)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            idea_id, team, session_num, session_date, idea.name, idea.rationale,
            idea.source, "llm" if "self" in idea.source.lower() else "web",
            idea.type, signature, int(similar_to_vetoed), status,
            rejection_reason, strategy_id,
        ),
    )


def save_strategy(
    conn: sqlite3.Connection,
    strategy_id: str,
    idea_id: str,
    team: str,
    session_num: int,
    name: str,
    symbol: str,
    timeframe: str,
    status: str,
    code_file: str,
    param_space: dict,
    best_params: dict | None,
    n_trades_is: int,
    n_trades_oos: int,
    config_sha: str,
    veto_reason: str | None = None,
    veto_scope: dict | None = None,
) -> None:
    # REPLACE y no INSERT porque una estrategia se puede re-juzgar cuando un
    # defecto nuestro le negó el juicio que le tocaba (decisions/0055). El
    # veredicto viejo no se pierde: queda en decisions/ y en el log del
    # rejuicio, que es donde vive el historial.
    conn.execute(
        """INSERT OR REPLACE INTO strategies (id, idea_id, team, session_num, name, symbol,
           timeframe, status, code_file, param_space, best_params, created_at,
           n_trades_is, n_trades_oos, gate_regime, veto_reason, veto_scope, config_sha)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            strategy_id, idea_id, team, session_num, name, symbol, timeframe,
            status, code_file, json.dumps(param_space),
            json.dumps(best_params) if best_params else None, _now(),
            # Siempre 'full' desde decisions/0027: el piso de operaciones pasó
            # a ser uniforme, así que ya no hay régimen atenuado por timeframe.
            n_trades_is, n_trades_oos, "full",
            veto_reason, json.dumps(veto_scope) if veto_scope else None, config_sha,
        ),
    )


def save_validation_report(
    conn: sqlite3.Connection,
    strategy_id: str,
    report,
    veto_reasons: list[str],
    challenger_verdict: str | None,
    risk_manager_consulted: bool,
    format_failures: int,
    monkey_seed: int,
    modo_debate: str = "una_pasada",
    debate=None,
) -> None:
    """`challenger_verdict` es siempre el FINAL (decisions/0095): en
    `una_pasada` es el único que hay; en `arbitrado`, el de la ronda 2 si la
    hubo. El de la ronda 1 y el rastro de la objeción van aparte, en `debate`.

    `debate` es un `ResultadoDebate` (team_agent.graph.session), leído aquí por
    atributo y no importado: en `una_pasada` no corre segunda ronda y llega
    `None`, con lo que todas las columnas del debate quedan en NULL salvo
    `debate_mode`.
    """
    eje = sonda = parametro = umbral = direccion = enunciado = None
    sonda_valor = sonda_detalle = None
    refutada = None
    verdict_r1 = None
    ronda2_dictamino = None
    if debate is not None:
        verdict_r1 = debate.verdict_r1
        # `None` (no hubo ronda 2) y `False` (se intentó y no dictaminó) NO se
        # pueden colapsar: sin esa distinción, "el adversario sostuvo su
        # objeción pese a su propia prueba" y "la ronda 2 se cayó" son la misma
        # fila (ver el comentario de la columna en schema.sql).
        ronda2_dictamino = (None if debate.ronda2_dictamino is None
                            else int(debate.ronda2_dictamino))
        if debate.objecion is not None:
            eje = debate.objecion.eje
            sonda = debate.objecion.sonda
            parametro = debate.objecion.parametro
            umbral = debate.objecion.umbral
            direccion = debate.objecion.direccion
            enunciado = debate.objecion.enunciado
        if debate.resultado_sonda is not None:
            sonda_valor = debate.resultado_sonda.valor
            sonda_detalle = json.dumps(debate.resultado_sonda.detalle)
        refutada = None if debate.refutada is None else int(debate.refutada)

    conn.execute(
        """INSERT INTO validation_reports (id, strategy_id, created_at,
           lookahead_columns, sharpe_at_1x_costs, sharpe_at_1_5x_costs,
           sharpe_at_2x_costs, plateau_width, plateau_neighbor_min,
           wf_profitable_windows, wf_total_windows, wf_equity_r2, wf_slope_per_trade,
           monkey_p_value, monkey_n_samples, monkey_seed, deflated_sharpe,
           n_optimizer_trials, expected_max_sharpe,
           tiempo_en_mercado, retorno_referencia, sharpe_referencia,
           sharpe_sin_habilidad, dd_estrategia, dd_referencia,
           pnl_share_by_asset,
           pnl_share_by_direction, veto_reasons, challenger_verdict,
           risk_manager_consulted, format_failures,
           debate_mode, challenger_verdict_r1, objecion_eje, objecion_sonda,
           objecion_parametro, objecion_umbral, objecion_direccion,
           objecion_enunciado, sonda_valor, sonda_detalle, objecion_refutada,
           ronda2_dictamino,
           config_sha)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,
                    ?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            uuid.uuid4().hex, strategy_id, _now(),
            json.dumps(report.lookahead_columns),
            report.sharpe_at_1x_costs, report.sharpe_at_1_5x_costs,
            report.sharpe_at_2x_costs, report.plateau_width, report.plateau_neighbor_min,
            report.wf_profitable_windows, report.wf_total_windows,
            report.wf_equity_r2, report.wf_slope_per_trade,
            report.monkey_p_value, report.monkey_n_samples, monkey_seed,
            report.deflated_sharpe, report.n_optimizer_trials,
            report.expected_max_sharpe_by_chance,
            report.tiempo_en_mercado, report.retorno_referencia,
            report.sharpe_referencia, report.sharpe_sin_habilidad,
            report.dd_estrategia, report.dd_referencia,
            json.dumps(report.pnl_share_by_asset),
            json.dumps(report.pnl_share_by_direction),
            json.dumps(veto_reasons), challenger_verdict,
            int(risk_manager_consulted), format_failures,
            modo_debate, verdict_r1, eje, sonda, parametro, umbral, direccion,
            enunciado, sonda_valor, sonda_detalle, refutada,
            ronda2_dictamino,
            report.config_sha,
        ),
    )


def save_backtest(
    conn: sqlite3.Connection,
    strategy_id: str,
    phase: str,
    ohlcv_index: pd.DatetimeIndex,
    result,
    params: dict,
    config_sha: str,
    experiment_dir: str | Path,
) -> None:
    """Guarda métricas en la base y las series en parquet.

    Las rutas se almacenan **relativas a `experiment_dir`**, igual que
    `code_file`: guardarlas absolutas ataría la base a la máquina que la creó,
    y guardarlas con el prefijo del directorio las duplicaría al releerlas.
    """
    returns_file = trades_file = None
    base = Path(experiment_dir)
    if result.n_trades > 0:
        returns = result.portfolio.returns().to_frame("return")
        returns_file = str(Path(write_returns(
            strategy_id, phase, returns, experiment_dir)).relative_to(base))
        trades = result.portfolio.trades.records_readable
        trades_file = str(Path(write_trades(
            strategy_id, phase, trades, experiment_dir)).relative_to(base))

    conn.execute(
        """INSERT INTO backtest_results (id, strategy_id, phase, period_start,
           period_end, params_used, sharpe, sortino, calmar, max_dd, total_return,
           profit_factor, expectancy, n_trades, win_rate, returns_file, trades_file,
           config_sha)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            uuid.uuid4().hex, strategy_id, phase,
            str(ohlcv_index[0].date()), str(ohlcv_index[-1].date()),
            json.dumps(params), result.sharpe_ratio, result.sortino_ratio,
            result.calmar_ratio, result.max_drawdown, result.total_return,
            None if result.profit_factor == float("inf") else result.profit_factor,
            result.expectancy, result.n_trades, result.win_rate,
            returns_file, trades_file, config_sha,
        ),
    )


def guardar_stop(
    strategy_id: str, stop_atr: float | None, experiment_dir: str | Path
) -> str:
    """Registra qué distancia de stop, si alguna, usó esta estrategia.

    SIDECAR, NO COLUMNA NI `best_params` (decisions/0119)
        Una columna nueva en `strategies` exige migrar el esquema de la
        fábrica, y `apply_schema` aborta con `SchemaDrift` en cuanto lo
        declarado no coincide con lo que ya hay en disco. Meterlo en
        `best_params` tampoco sirve: cuatro consumidores hacen
        `generate_signals(**e.params)` directo desde la base
        (`verificar_mt5.py`, `verificar_mt5_par.py`,
        `team_agent/scripts/recalcular_referencia.py`,
        `notebooks/_build_estrategia.py`), y `stop_atr` no es un parámetro de
        `generate_signals` -- colarlo ahí los revienta con `TypeError`
        (decisions/0117). El sidecar sigue el patrón que ya usan
        `*_returns.parquet` y `*_trades.parquet`: un archivo por estrategia,
        fuera del esquema versionado.

    `stop_atr=None` se escribe igual que un valor real: distinguir "esta
    estrategia eligió no usar stop" de "no se registró nada" es el dato que
    el brazo `declarado_opcional` existe para producir. Sin la clave presente
    con valor `null`, una fila ausente sería ambigua entre las dos.
    """
    destino = Path(experiment_dir) / "backtests" / strategy_id / "stop.json"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps({"stop_atr": stop_atr}), encoding="utf-8")
    return str(destino.relative_to(Path(experiment_dir)))


def guardar_estres_ajuste(
    strategy_id: str, estres, experiment_dir: str | Path
) -> str:
    """Sidecar con el estrés de costes del tramo de ajuste (decisions/0143).

    Sidecar y no columna, por lo mismo que `guardar_stop`: `apply_schema`
    aborta con `SchemaDrift` en cuanto lo declarado no coincide con lo que ya
    hay en disco, y estas cuatro cifras no las necesita ninguna consulta del
    análisis principal. Se guardan igualmente porque son la evidencia de por
    qué una estrategia no llegó a evaluarse.

    Se escribe para TODA estrategia que llega a backtest, vete o no: la
    distribución del Sharpe a 2× sobre las que pasaron es lo que dice si el
    umbral está bien puesto.
    """
    destino = Path(experiment_dir) / "backtests" / strategy_id / "estres_ajuste.json"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(dataclasses.asdict(estres)), encoding="utf-8")
    return str(destino.relative_to(Path(experiment_dir)))


class SessionStore:
    """Escribe a disco lo que produce una sesión, a medida que ocurre.

    Es opcional en el runner: sin store, la sesión corre igual y no persiste
    nada. Eso mantiene los tests del grafo sin depender de una base.

    ESCRIBE INCREMENTALMENTE, NO AL FINAL
        Cada idea se confirma en cuanto se resuelve. Una sesión que se corta a
        la mitad conserva lo que ya había hecho, en lugar de perderlo todo. Es
        la diferencia entre poder reanudar y tener que volver a empezar.

    UN CANDADO PARA LA BASE
        Las ideas se procesan en paralelo y comparten esta conexión. Una
        conexión de SQLite no es segura entre hilos, así que toda escritura pasa
        por el candado. El coste es nulo: escribir unas pocas filas dura
        microsegundos frente a los minutos que tarda el modelo.

        Los parquet no necesitan candado — cada estrategia escribe en su propio
        directorio y dos hilos nunca tocan el mismo archivo.
    """

    def __init__(self, conn: sqlite3.Connection, experiment_dir: str | Path, team: str,
                 session_num: int, config_sha: str):
        self.conn = conn
        self._lock = threading.Lock()
        self.dir = Path(experiment_dir)
        self.team = team
        self.session_num = session_num
        self.config_sha = config_sha
        self.session_date = str(datetime.now(timezone.utc).date())

    def record_code(self, strategy_id: str, source: str, valid: bool) -> str:
        """Guarda el código generado, válido o no.

        El código que **no** compila también se guarda: cómo falla un modelo al
        escribir código es una diferencia entre equipos tan medible como cuántas
        estrategias aprueba, y se perdería si solo se guardaran los aciertos.
        """
        sid = strategy_id if valid else f"{strategy_id}.INVALIDO"
        return save_strategy_code(sid, self.team, source, self.dir, self.session_num)

    def guardar_portfolio(self, r, n_dormant: int = 0, n_vetoed: int = 0) -> None:
        """Deja una fila por sesión con el reparto y lo que rinde el conjunto.

        La Team Memory guarda el portfolio VIGENTE, que es una foto: se
        sobrescribe cada sesión y no dice cómo se llegó ahí. El resultado
        primario del pre-registro es la trayectoria del Sharpe del portfolio a
        lo largo del experimento, así que hace falta una fila por sesión y no
        un estado final (decisions/0076).

        Los pesos van serializados enteros: sin ellos se puede ver que el
        Sharpe subió y no por qué, que es la mitad interesante.
        """
        ruta = ""
        if getattr(r, "retornos", None) is not None and len(r.retornos):
            destino = self.dir / "portfolio" / f"{self.team}_s{self.session_num:03d}.parquet"
            destino.parent.mkdir(parents=True, exist_ok=True)
            r.retornos.to_frame("return").to_parquet(destino)
            ruta = str(destino.relative_to(self.dir))

        acum = float((1.0 + r.retornos).prod() - 1.0) if len(r.retornos) else 0.0
        with self._lock:
            self.conn.execute(
                """INSERT INTO portfolio_sessions
                   (team, session_num, session_date, weights, n_active, n_dormant,
                    n_vetoed, portfolio_sharpe, portfolio_sortino, portfolio_max_dd,
                    portfolio_total_return, benchmark_return, portfolio_returns_file,
                    config_sha)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (self.team, self.session_num, self.session_date,
                 json.dumps(r.pesos), r.n_estrategias, n_dormant, n_vetoed,
                 float(r.sharpe), None, float(r.max_drawdown), acum, None,
                 ruta, self.config_sha))
            self.conn.commit()

    def retornos_de(self, strategy_ids: list[str], fase: str = "outsample") -> dict:
        """Recupera las series de retornos guardadas, por identificador.

        Se salta en silencio las que no tengan parquet: una estrategia aprobada
        antes de que existiera la persistencia de series no debe impedir que se
        reparta el resto (decisions/0068).
        """
        import pandas as pd

        if not strategy_ids:
            return {}
        marcas = ",".join("?" * len(strategy_ids))
        filas = self.conn.execute(
            f"SELECT strategy_id, returns_file FROM backtest_results "
            f"WHERE phase = ? AND strategy_id IN ({marcas})",
            (fase, *strategy_ids)).fetchall()

        salida = {}
        for sid, rf in filas:
            if not rf:
                continue
            ruta = Path(self.dir) / rf
            if ruta.exists():
                salida[sid] = pd.read_parquet(ruta)["return"]
        return salida

    def record_outcome(
        self, outcome, idea, code_file: str, param_space: dict | None,
        best_params: dict | None, veto_scope: dict | None = None,
    ) -> None:
        """Confirma en la base una idea ya resuelta, prosperase o no."""
        estado = "ACTIVE" if outcome.approved else "VETOED"
        with self._lock:
            self._record_outcome(outcome, idea, code_file, param_space,
                                 best_params, veto_scope, estado)

    def _record_outcome(self, outcome, idea, code_file, param_space, best_params,
                        veto_scope, estado) -> None:
        save_strategy(
            self.conn, outcome.strategy_id, f"idea_{outcome.strategy_id}", self.team,
            self.session_num, idea.name, *_symbol_tf(outcome.strategy_id),
            estado, code_file, param_space or {}, best_params,
            outcome.n_trades_is, outcome.n_trades_oos, self.config_sha,
            veto_reason=outcome.reason, veto_scope=veto_scope,
        )
        # La idea ya está anotada desde que el Researcher la produjo: aquí se
        # cierra con su desenlace, en lugar de insertarla otra vez.
        actualizadas = self.conn.execute(
            """UPDATE ideas SET status=?, rejection_reason=?, strategy_id=?
               WHERE team=? AND session_num=? AND title=? AND status='PENDING'""",
            ("APPROVED" if outcome.approved else "REJECTED",
             None if outcome.approved else outcome.reason,
             outcome.strategy_id, self.team, self.session_num, idea.name),
        ).rowcount
        if not actualizadas:
            # Ya estaba resuelta: es un rejuicio (decisions/0055). Se busca por
            # `strategy_id`, que es lo que identifica a esta estrategia
            # concreta, en vez de por título y estado PENDING.
            actualizadas = self.conn.execute(
                """UPDATE ideas SET status=?, rejection_reason=?
                   WHERE strategy_id=?""",
                ("APPROVED" if outcome.approved else "REJECTED",
                 None if outcome.approved else outcome.reason,
                 outcome.strategy_id),
            ).rowcount
        if not actualizadas:
            # Sin fila previa —una corrida sin `record_ideas`— se inserta.
            save_idea(
                self.conn, f"idea_{outcome.strategy_id}", self.team,
                self.session_num, self.session_date, idea, "", False,
                "APPROVED" if outcome.approved else "REJECTED",
                strategy_id=outcome.strategy_id,
                rejection_reason=None if outcome.approved else outcome.reason,
            )
        self.conn.commit()

    def record_ideas(self, ideas: list, firma_de) -> None:
        """Anota las ideas recién generadas, antes de procesar ninguna."""
        with self._lock:
            save_ideas_pendientes(self.conn, self.team, self.session_num,
                                  self.session_date, ideas, firma_de)

    def record_backtests(self, strategy_id: str, split, bt_is, bt_oos, params: dict) -> None:
        # Los parquet se escriben fuera del candado: cada estrategia tiene su
        # propio directorio, así que no hay carrera y no conviene serializar la
        # parte lenta.
        with self._lock:
            self._record_backtests(strategy_id, split, bt_is, bt_oos, params)

    def _record_backtests(self, strategy_id: str, split, bt_is, bt_oos, params: dict) -> None:
        save_backtest(self.conn, strategy_id, "insample", split.in_sample.index,
                      bt_is, params, self.config_sha, self.dir)
        save_backtest(self.conn, strategy_id, "outsample", split.out_of_sample.index,
                      bt_oos, params, self.config_sha, self.dir)
        self.conn.commit()

    def record_stop(self, strategy_id: str, stop_atr: float | None) -> None:
        """Sidecar `stop.json` con la distancia elegida, o `None` si el
        optimizador decidió no usar stop (`declarado_opcional`).

        Sin candado: igual que los parquet, cada estrategia escribe en su
        propio directorio y dos hilos nunca tocan el mismo archivo.
        """
        guardar_stop(strategy_id, stop_atr, self.dir)

    def record_estres_ajuste(self, strategy_id: str, estres) -> None:
        """Sidecar `estres_ajuste.json`. Sin candado: como los parquet y como
        `stop.json`, cada estrategia escribe en su propio directorio."""
        guardar_estres_ajuste(strategy_id, estres, self.dir)

    def record_validation(self, strategy_id: str, report, veto_reasons, verdict,
                          rm_consulted: bool, format_failures: int, monkey_seed: int,
                          modo_debate: str = "una_pasada", debate=None) -> None:
        with self._lock:
            save_validation_report(self.conn, strategy_id, report, veto_reasons,
                                   verdict, rm_consulted, format_failures, monkey_seed,
                                   modo_debate, debate)
            self.conn.commit()


def _symbol_tf(strategy_id: str) -> tuple[str, str]:
    """Recupera símbolo y timeframe del identificador (`TIPO_symbol_tf_hash`)."""
    partes = strategy_id.split("_")
    return (partes[1], partes[2]) if len(partes) >= 4 else ("desconocido", "desconocido")


def siguiente_sesion(conn: sqlite3.Connection, team: str) -> int:
    """El número que le toca a la próxima sesión de este equipo.

    Se deriva de la base y no lo elige quien lanza la corrida. `run_pilot.py`
    lo dejaba fijo en 1, así que cinco corridas distintas quedaron con el mismo
    número y son indistinguibles (decisions/0040).
    """
    fila = conn.execute(
        "SELECT MAX(session_num) FROM sessions WHERE team = ?", (team,)
    ).fetchone()
    return (fila[0] or 0) + 1


def abrir_sesion(
    conn: sqlite3.Connection, team: str, session_num: int, config_sha: str,
    models: dict[str, str], n_ideas_requested: int, data_source: str,
    memory_mode: str = "completa", debate_mode: str = "una_pasada",
    asignador: str = "ninguno",
) -> str:
    """Anota la sesión al empezar, no al terminar.

    Si la corrida se corta a la mitad queda constancia de que existió y de con
    qué se lanzó, en lugar de desaparecer sin rastro.
    """
    sid = f"{team}_s{session_num:03d}_{uuid.uuid4().hex[:6]}"
    conn.execute(
        """INSERT INTO sessions (id, team, session_num, started_at, models,
           n_ideas_requested, data_source, config_sha, memory_mode, debate_mode,
           asignador)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (sid, team, session_num, _now(), json.dumps(models, sort_keys=True),
         n_ideas_requested, data_source, config_sha, memory_mode, debate_mode,
         asignador),
    )
    conn.commit()
    return sid


def anotar_asignador(conn: sqlite3.Connection, session_id: str, celdas, fuera_de_celda: int,
                     sin_cubrir) -> None:
    """Las celdas que sorteó el asignador y cuánto las respetó el investigador (H3)."""
    conn.execute(
        "UPDATE sessions SET celdas_asignadas=? WHERE id=?",
        (json.dumps({"celdas": [list(c) for c in celdas], "fuera_de_celda": fuera_de_celda,
                     "sin_cubrir": [list(c) for c in sin_cubrir]}), session_id))
    conn.commit()


def guardar_costes(
    conn: sqlite3.Connection, session_id: str, team: str, session_num: int,
    libro, modelos: dict[str, str],
) -> None:
    """Una fila por rol. El reparto no se agrega: una vez sumado se pierde."""
    for rol, g in sorted(libro.por_rol().items()):
        conn.execute(
            """INSERT INTO session_costs (id, session_id, team, session_num, role,
               model, calls, failures, input_tokens, output_tokens, seconds,
               fresh_input_tokens, cache_creation_tokens, cache_read_tokens, cost_usd)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (uuid.uuid4().hex, session_id, team, session_num, rol,
             modelos.get(rol), g.calls, g.failures, g.input_tokens,
             g.output_tokens, g.seconds, g.fresh_input_tokens,
             g.cache_creation_tokens, g.cache_read_tokens, g.cost_usd),
        )
    conn.commit()


def cerrar_sesion(
    conn: sqlite3.Connection, session_id: str, result, duracion: float,
    usage: dict | None = None,
) -> None:
    """Completa la fila con lo que solo se sabe al final."""
    u = usage or {}
    conn.execute(
        """UPDATE sessions SET finished_at=?, duration_seconds=?, mode=?,
           n_ideas_generated=?, duplicates_dropped=?, off_universe_dropped=?,
           similar_to_vetoed=?, web_ratio=?, format_failures=?,
           dropped_at_coder=?, dropped_at_optimizer=?, dropped_at_gates=?,
           n_approved=?, input_tokens=?, output_tokens=?, llm_calls=?
           WHERE id=?""",
        (
            _now(), duracion, result.mode, result.ideas_generated,
            result.duplicates_dropped, result.off_universe_dropped,
            result.similar_to_vetoed, result.web_ratio, result.format_failures,
            result.dropped_at("coder"), result.dropped_at("optimizer"),
            result.dropped_at("gates"), len(result.approved),
            u.get("input_tokens"), u.get("output_tokens"), u.get("calls"),
            session_id,
        ),
    )
    conn.commit()
