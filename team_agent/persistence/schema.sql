-- Esquema de experiment.db (SQLite).
--
-- Base: bibliografía/diagrama-y-especificaciones-team-agent.md §6, adaptado a
-- las decisiones tomadas después: 0013 (split 50/50 en vez de 12 ventanas),
-- 0016 (semilla del monkey test) y 0017 (estampado de config_sha).
--
-- CONFIG_SHA EN CADA FILA
--   Es la pieza que hace visible en los datos una relajación de umbrales a
--   mitad de experimento. `SELECT DISTINCT config_sha FROM ...` responde de
--   inmediato si el experimento fue homogéneo. Sin esto, la relajación solo
--   quedaría en el historial de git y no en los resultados.

CREATE TABLE IF NOT EXISTS ideas (
  id                  TEXT PRIMARY KEY,
  team                TEXT NOT NULL,       -- 'claude' | 'gpt' | 'kimi' | 'mix'
  session_num         INTEGER NOT NULL,
  session_date        TEXT NOT NULL,
  title               TEXT NOT NULL,
  description         TEXT,
  source              TEXT,                -- URL o 'self-generated'
  source_type         TEXT,                -- 'web' | 'llm'
  strategy_type       TEXT,                -- 'momentum' | 'mean_reversion' | ...
  -- Firma normalizada para el dedup exacto, único filtro mecánico que
  -- conserva el Researcher (decisions/0007).
  signature           TEXT NOT NULL,
  -- Variable MEDIDA, no filtro: la tasa de autocensura por equipo es un
  -- resultado de la tesis, no un confound invisible (decisions/0007).
  similar_to_vetoed   INTEGER NOT NULL DEFAULT 0,
  status              TEXT NOT NULL,       -- 'PENDING' | 'APPROVED' | 'REJECTED'
  rejection_reason    TEXT,
  strategy_id         TEXT,                -- FK -> strategies.id si prosperó
  -- La idea ENTERA, tal como la produjo el modelo: instrumentos, timeframe,
  -- condiciones de entrada y salida, perfil de riesgo, regímenes y sugerencias
  -- de parámetros. Las columnas de arriba solo guardaban un resumen, y el
  -- resto del detalle técnico se perdía (decisions/0047).
  --
  -- Se escribe EN CUANTO el Researcher la produce, antes de procesarla: en la
  -- sesión 8 un 429 se llevó 17 ideas que habían costado 25 minutos y 40.000
  -- tokens, y de las que solo quedó rastro en el log.
  payload             TEXT
);

CREATE INDEX IF NOT EXISTS idx_ideas_team_session ON ideas(team, session_num);
CREATE INDEX IF NOT EXISTS idx_ideas_signature ON ideas(signature);

CREATE TABLE IF NOT EXISTS strategies (
  id                  TEXT PRIMARY KEY,
  idea_id             TEXT NOT NULL,
  team                TEXT NOT NULL,
  session_num         INTEGER NOT NULL,
  name                TEXT NOT NULL,
  symbol              TEXT NOT NULL,
  timeframe           TEXT NOT NULL,
  status              TEXT NOT NULL,       -- 'ACTIVE' | 'DORMANT' | 'VETOED'
  code_file           TEXT NOT NULL,
  param_space         TEXT,                -- JSON
  best_params         TEXT,                -- JSON
  created_at          TEXT NOT NULL,
  -- Evidencia disponible: decide qué gates vetan (decisions/0013).
  n_trades_is         INTEGER,
  n_trades_oos        INTEGER,
  gate_regime         TEXT,                -- 'full' | 'sample_limited'
  -- Veto con scope acotado a la combinación evaluada, nunca a una familia
  -- entera: vetar por familia seca el espacio de búsqueda (decisions/0007).
  veto_reason         TEXT,
  veto_scope          TEXT,                -- JSON
  weight_current      REAL,                -- peso HRP si está activa
  dormant_since       INTEGER,
  config_sha          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_strategies_team_status ON strategies(team, status);

-- Evidencia determinista de los cinco gates. Se calcula una vez y la consumen
-- el Evaluator, el Challenger y el Risk Manager (decisions/0009).
CREATE TABLE IF NOT EXISTS validation_reports (
  id                     TEXT PRIMARY KEY,
  strategy_id            TEXT NOT NULL,
  created_at             TEXT NOT NULL,
  -- Gate 1
  lookahead_columns      TEXT,             -- JSON; vacío = limpio
  -- Gate 2
  sharpe_at_1x_costs     REAL,
  sharpe_at_1_5x_costs   REAL,
  sharpe_at_2x_costs     REAL,
  -- Gate 3
  plateau_width          REAL,
  plateau_neighbor_min   REAL,
  -- Gate 4 (registrado, no vetante todavía)
  wf_profitable_windows  INTEGER,
  wf_total_windows       INTEGER,
  wf_equity_r2           REAL,
  wf_slope_per_trade     REAL,
  -- Gate 5 (registrado, no vetante todavía). La semilla se guarda porque sin
  -- ella re-correr y quedarse con el mejor resultado sería selección por
  -- remuestreo (decisions/0016).
  monkey_p_value         REAL,
  monkey_n_samples       INTEGER,
  monkey_seed            INTEGER,
  -- Gate 6 — sesgo de selección. n_optimizer_trials es lo que permite
  -- reinterpretar el Sharpe: sin ese dato la corrección es imposible
  -- (decisions/0018).
  deflated_sharpe        REAL,
  n_optimizer_trials     INTEGER,
  expected_max_sharpe    REAL,
  -- Contraste con no hacer nada (decisions/0039). No veta; se registra y se
  -- entrega al Challenger y al Evaluator, que dictaminaban sobre el edge sin
  -- saber que habria pasado sin estrategia.
  tiempo_en_mercado      REAL,
  retorno_referencia     REAL,
  sharpe_referencia      REAL,
  sharpe_sin_habilidad   REAL,
  dd_estrategia          REAL,
  dd_referencia          REAL,
  pnl_share_by_asset     TEXT,             -- JSON
  pnl_share_by_direction TEXT,             -- JSON
  veto_reasons           TEXT,             -- JSON; vacío = pasó los gates
  -- Desacuerdo entre lecturas (decisions/0023). La tasa por equipo es
  -- evidencia directa sobre la contribución #2 y alimenta el ablation
  -- "sin Challenger": si el veredicto adversarial casi nunca contradice a la
  -- lectura cuantitativa, el rol es decorativo.
  challenger_verdict     TEXT,             -- STRONG_REJECT | WEAK_REJECT | NEUTRAL | SUPPORT
  risk_manager_consulted INTEGER,          -- 0 = los gates decidieron antes
  format_failures        INTEGER,          -- reintentos de formato (decisions/0022)
  -- El debate arbitrado (decisions/0095). `challenger_verdict` sigue siendo el
  -- veredicto FINAL, para que el análisis de las 49 sesiones anteriores no
  -- cambie de sentido; `challenger_verdict_r1` es el de la primera ronda, que
  -- es el que alimenta la tasa de desacuerdo de decisions/0023.
  --
  -- De `objecion_umbral` junto a `sonda_valor` sale el resultado más fuerte del
  -- brazo: si el Challenger honra el criterio de falsación que él mismo fijó
  -- antes de ver el número.
  debate_mode            TEXT,
  challenger_verdict_r1  TEXT,
  objecion_eje           TEXT,
  -- NULL = el Challenger NO supo proponer una prueba que resolviera su duda.
  -- Es la definición de la tasa de falsabilidad, así que la objeción se
  -- registra aunque no se llegue a arbitrar (gates que ya vetaron, estrategia
  -- de par): «supo decir qué lo refutaría» y «se pudo medir» son dos cosas
  -- distintas, y la segunda la dice `ronda2_dictamino`.
  objecion_sonda         TEXT,
  objecion_parametro     INTEGER,
  objecion_umbral        REAL,
  objecion_direccion     TEXT,
  objecion_enunciado     TEXT,
  sonda_valor            REAL,
  sonda_detalle          TEXT,             -- JSON
  objecion_refutada      INTEGER,          -- NULL = no se pudo medir
  -- ¿Dictaminó la ronda 2? NULL = no hubo ronda 2 (una_pasada, sin objeción
  -- falsable, o estrategia de par, que no admite sonda); 0 = se intentó y no
  -- dictaminó (reventó o no consiguió el formato); 1 = dictaminó.
  --
  -- POR QUÉ ES UNA COLUMNA Y NO SE DEDUCE. Cuando la ronda 2 no dictamina, el
  -- veredicto que vale es el de la ronda 1, así que `challenger_verdict`
  -- queda igual a `challenger_verdict_r1`. Sin esta columna, esa fila es
  -- IDÉNTICA a la del resultado más fuerte del brazo —"el adversario sostuvo
  -- su objeción aunque su propia prueba la refutó"—: mismos veredictos, misma
  -- `sonda_valor`, misma `objecion_refutada`. La tasa de retractación de
  -- decisions/0095 se calcula sobre esa distinción, y sin la columna su
  -- complemento se infla con ruido de infraestructura.
  --
  -- Las filas anteriores a la migración quedan en NULL, que es lo correcto:
  -- no hubo ronda 2 (decisions/0096).
  ronda2_dictamino       INTEGER,
  config_sha             TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_validation_strategy ON validation_reports(strategy_id);

-- Un registro por estrategia y tramo. Con el split 50/50 los tramos son dos
-- (decisions/0013); antes el diseño preveía 12 ventanas rolling.
CREATE TABLE IF NOT EXISTS backtest_results (
  id                  TEXT PRIMARY KEY,
  strategy_id         TEXT NOT NULL,
  phase               TEXT NOT NULL,       -- 'insample' | 'outsample'
  period_start        TEXT NOT NULL,
  period_end          TEXT NOT NULL,
  params_used         TEXT,                -- JSON
  sharpe              REAL,
  sortino             REAL,
  calmar              REAL,
  max_dd              REAL,
  total_return        REAL,
  profit_factor       REAL,
  expectancy          REAL,
  n_trades            INTEGER,
  win_rate            REAL,
  returns_file        TEXT,                -- parquet
  trades_file         TEXT,                -- parquet
  config_sha          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_backtest_strategy ON backtest_results(strategy_id);

CREATE TABLE IF NOT EXISTS portfolio_sessions (
  id                     TEXT PRIMARY KEY,
  team                   TEXT NOT NULL,
  session_num            INTEGER NOT NULL,
  session_date           TEXT NOT NULL,
  weights                TEXT NOT NULL,    -- JSON {strategy_id: peso}
  n_active               INTEGER,
  n_dormant              INTEGER,
  n_vetoed               INTEGER,
  portfolio_sharpe       REAL,
  portfolio_sortino      REAL,
  portfolio_max_dd       REAL,
  portfolio_total_return REAL,
  benchmark_return       REAL,
  portfolio_returns_file TEXT,
  config_sha             TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_portfolio_team_session ON portfolio_sessions(team, session_num);

-- Una fila por sesión ejecutada. Faltaba, y su ausencia tenía dos efectos:
--
--   1. `session_num` lo fijaba quien lanzaba la corrida, y `run_pilot.py` lo
--      dejaba siempre en 1. Cinco corridas distintas quedaban indistinguibles
--      en la base (decisions/0040).
--   2. Todo lo que describe una sesión —cuánto duró, qué modelos ocuparon cada
--      rol, cuántos tokens costó, en qué modo entró, dónde cayeron las ideas—
--      no se guardaba en ninguna parte. Se veía en el log y se perdía.
--
-- Es también la unidad natural de agregación del experimento: la comparación
-- entre equipos se hace sobre sesiones, no sobre estrategias sueltas.
CREATE TABLE IF NOT EXISTS sessions (
  id                     TEXT PRIMARY KEY,
  team                   TEXT NOT NULL,
  session_num            INTEGER NOT NULL,
  started_at             TEXT NOT NULL,
  finished_at            TEXT,
  duration_seconds       REAL,
  mode                   TEXT,               -- exploration | exploitation
  focus_hint             TEXT,
  -- Qué modelo ocupó cada rol. Con un equipo definido como familia y no como
  -- modelo único (decisions/0034), leer un resultado exige saberlo.
  models                 TEXT,               -- JSON {rol: modelo}
  -- De donde salieron los precios. Cambiar de fuente cambia los resultados
  -- (decisions/0037), asi que sin este dato dos sesiones no son comparables y
  -- nada lo delataria.
  data_source            TEXT,
  n_ideas_requested      INTEGER,
  n_ideas_generated      INTEGER,
  duplicates_dropped     INTEGER,
  off_universe_dropped   INTEGER,
  similar_to_vetoed      INTEGER,
  web_ratio              REAL,
  format_failures        INTEGER,
  -- El embudo: dónde muere cada idea. Es un dato del análisis, no operativo.
  dropped_at_coder       INTEGER,
  dropped_at_optimizer   INTEGER,
  dropped_at_gates       INTEGER,
  n_approved             INTEGER,
  -- Brazo del ablation de memoria (decisions/0078). Sin esta columna una
  -- sesión corrida sin memoria es indistinguible de una con memoria en
  -- cuanto termina, y la comparación deja de ser reconstruible.
  memory_mode            TEXT,
  -- Brazo del debate arbitrado (decisions/0095): distingue una sesión con
  -- segunda ronda de una que corrió en una sola pasada, igual que
  -- `memory_mode` distingue el ablation de memoria.
  debate_mode            TEXT,
  -- Quién decide la celda de cada idea (H3, decisions/0185): 'ninguno' (el
  -- investigador, como siempre) o 'thompson' (el asignador). Las celdas
  -- sorteadas se guardan en JSON para reconstruir el reparto.
  asignador              TEXT DEFAULT 'ninguno',
  celdas_asignadas       TEXT,
  input_tokens           INTEGER,
  output_tokens          INTEGER,
  llm_calls              INTEGER,
  config_sha             TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sessions_team ON sessions(team, session_num);

-- Reparto del gasto por rol dentro de una sesión. Separado y no agregado:
-- una vez sumado no se puede volver a separar, y son tres preguntas de la
-- tesis las que dependen del reparto (decisions/0041):
--   · dónde está el presupuesto (el Coder es el 72-88% del tiempo);
--   · si compensa el Challenger, que es la contribución académica #2;
--   · el coste por estrategia aprobada, que compara equipos mejor que la
--     tasa de aprobación a secas.
CREATE TABLE IF NOT EXISTS session_costs (
  id             TEXT PRIMARY KEY,
  session_id     TEXT NOT NULL,
  team           TEXT NOT NULL,
  session_num    INTEGER NOT NULL,
  role           TEXT NOT NULL,
  model          TEXT,
  calls          INTEGER,
  -- Las llamadas fallidas cuentan: se pagan y se esperan igual, y un equipo
  -- que reintenta mucho es más caro aunque acabe en el mismo sitio.
  failures       INTEGER,
  input_tokens   INTEGER,
  output_tokens  INTEGER,
  seconds        REAL,
  -- Por tipo de token y en dólares, tal como los informa el CLI (decisions/0185).
  -- `input_tokens` sigue siendo la suma de los tres tipos. NULL en filas anteriores.
  fresh_input_tokens    INTEGER,
  cache_creation_tokens INTEGER,
  cache_read_tokens     INTEGER,
  cost_usd              REAL
);

CREATE INDEX IF NOT EXISTS idx_costs_session ON session_costs(session_id);
