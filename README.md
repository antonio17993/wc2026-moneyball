# Mundial 2026 Moneyball

Proyecto de portfolio de Machine Learning sobre los **104 partidos reales del
Mundial 2026**: limpieza de datos, un modelo supervisado (¿que predice ganar
un partido?), clustering no supervisado de arquetipos de jugador, un analisis
de eficacia goleadora (xG vs. goles reales) y un dashboard interactivo en
Streamlit que sirve todo ello sin reentrenar nada en caliente.

Los datos proceden de los informes oficiales **FIFA PMSR** (Physical & Match
Summary Report) de los 104 partidos del torneo — no son datos sinteticos.

## Arquitectura

```mermaid
flowchart LR
    X[Excel maestro<br/>PMSR extraido, 104 partidos] --> P[src/data_prep.py<br/>normaliza alias de metricas,<br/>parsea valores, construye tablas tidy]
    P --> D[(data/processed<br/>matches · team_match ·<br/>player_match · player_tournament)]
    D --> N[notebooks/moneyball_analysis.ipynb<br/>EDA + modelo supervisado +<br/>clustering + analisis xG]
    N --> M[(models/<br/>outcome_model.joblib · player_clusters.csv ·<br/>team_xg_summary.csv · metrics.json)]
    D --> A[app/app.py<br/>Streamlit]
    M --> A
```

El notebook hace todo el trabajo pesado (entrenar, validar, clusterizar) y
guarda los resultados ya calculados en `models/`. La app de Streamlit solo
lee esos artefactos y los datos procesados — arranca en segundos y no
reentrena nada al cargar.

## Por que este dataset

El fichero fuente (`data/raw/wc2026_pmsr_master.xlsx`) se construyo
incrementalmente partido a partido (M01 a M104) extrayendo texto de 104 PDF
oficiales distintos. Esto genero un problema de calidad de datos real y
interesante: **la misma metrica aparece con hasta 5 nombres distintos**
segun el lote de partidos en el que se extrajo (p. ej. `total_distance_km`,
`total_distance_covered` y `total_distance_covered_km` son la misma metrica).
`src/data_prep.py` documenta y corrige esto en un unico sitio — ver la
seccion "Limpieza de datos" mas abajo.

## Stack

- **pandas / numpy** para la limpieza y el feature engineering
- **scikit-learn** para el modelo supervisado (clasificacion W/D/L) y el
  clustering (PCA + KMeans)
- **Jupyter + matplotlib** para el notebook de analisis
- **Streamlit + Plotly** para el dashboard interactivo

## Estructura del repo

```
.
├── data/
│   ├── raw/wc2026_pmsr_master.xlsx   # excel fuente
│   └── processed/                     # tablas tidy (generadas por data_prep.py)
├── src/
│   └── data_prep.py                   # limpieza y normalizacion
├── notebooks/
│   └── moneyball_analysis.ipynb       # EDA + modelos, ya ejecutado
├── models/                             # artefactos entrenados (los consume la app)
├── app/
│   ├── app.py                          # dashboard Streamlit
│   └── theme.py                        # paleta de colores compartida
└── requirements.txt
```

## Como ejecutarlo

Requiere Python 3.10+.

```bash
git clone <tu-fork-de-este-repo>
cd wc2026-moneyball
pip install -r requirements.txt

# el repo ya incluye data/processed/ y models/ generados, asi que puedes
# lanzar el dashboard directamente:
streamlit run app/app.py
```

Para regenerar todo desde cero (por ejemplo tras tocar `src/data_prep.py` o
el notebook):

```bash
python src/data_prep.py
jupyter nbconvert --to notebook --execute --inplace notebooks/moneyball_analysis.ipynb
streamlit run app/app.py
```

## Limpieza de datos

`src/data_prep.py` parte del Excel maestro y aplica, entre otras cosas:

- **Normalizacion de alias de metricas**: para cada grupo de nombres
  alternativos (p. ej. las 5 variantes de "distancia recorrida en zona 4"),
  se comprobo que la suma de partidos cubiertos por todos los alias es
  exactamente 104/104 sin solape — es decir, son la misma metrica renombrada,
  no metricas distintas. Se canonicalizan a un unico nombre.
- **Parseo de valores con formato mixto**: los valores llegan como texto con
  unidades y, a veces, un numero secundario entre parentesis (`"16 (4)"`,
  `"107.3 km"`, `"90 %"`); se extraen a `float` de forma robusta.
- **Normalizacion de fase de torneo**: `"R32"` y `"Round of 32"` son la misma
  fase con dos etiquetas distintas en el fichero original (un unico partido,
  M73, quedo con la etiqueta antigua).
- **Union jugador-partido**: los datos fisicos y de progresion de balon
  (line breaks) de cada jugador se cruzan por `(partido, equipo, dorsal)`.
  ~3.3% de las apariciones de jugador no tienen dato fisico emparejado
  (probablemente suplentes con muy pocos minutos); se conservan con el dato
  fisico en nulo en vez de descartar la fila entera.

## Metodologia de los modelos

### Modelo supervisado: ¿que predice ganar un partido?

Clasificacion multiclase (W/D/L) sobre las 208 filas equipo-partido,
comparando variables de **estilo de juego puro** (posesion, fases de juego,
progresion, presion) contra anadir **calidad de remate** (xG, tiros a
puerta). Validado con `StratifiedGroupKFold` **agrupando por `match_no`**
para que las dos filas de un mismo partido nunca se repartan entre train y
test (evita fuga de datos por la correlacion obvia entre las dos mitades de
un mismo partido).

Resultado: el estilo de juego solo ya predice muy por encima del baseline
(61% de accuracy vs. 38% prediciendo siempre la clase mayoritaria);
anadir calidad de remate lo mejora a 65%. El modelo **casi nunca acierta un
empate** (limitacion documentada en el notebook y en el dashboard, no
escondida).

### Clustering no supervisado: arquetipos de jugador

PCA + KMeans (k=4, elegido por silhouette score) sobre metricas fisicas y de
progresion de balon normalizadas por partido, para jugadores con 3+ partidos.
**Validacion de que el clustering capturo señal real**: sin darle la posicion
oficial como input, el modelo separa a los porteros en su propio cluster de
forma perfectamente nitida (velocidad punta ~23 km/h vs. ~32-33 km/h del
resto). Los otros tres arquetipos (progresores creativos, motores de alta
intensidad, perfil posicional/defensivo) se solapan mas entre si — esperable
en el futbol moderno, donde los roles fijos se difuminan.

### xG vs. goles reales

Comparacion simple pero reveladora: **España, la campeona, terminó el
torneo con más xG acumulado que goles marcados** — no gano siendo el equipo
mas clinico, lo cual por si solo cuestiona la narrativa de que "quien
finaliza mejor de lo esperado, gana". Paises Bajos, Inglaterra y Japon
fueron los mas clinicos (goles muy por encima de su xG).

## Limitaciones honestas

- **Tamano muestral pequeno para el modelo supervisado** (208 filas): los
  resultados son informativos, no una herramienta de prediccion de apuestas.
- **Los penaltis de eliminatorias no estan en los datos**: 4 partidos de
  eliminatoria terminaron empatados tras el tiempo reglamentario (Alemania,
  Marruecos, Australia, Colombia); el dataset no incluye el resultado de la
  tanda de penaltis, asi que su columna `result` refleja el marcador antes
  de penaltis, no quien avanzo realmente.
- **La cobertura de algunas metricas es parcial**: `attempts_goal` (tiros
  totales, no solo a puerta) solo esta disponible en 4 de los 104 partidos;
  se conserva en los datos pero no se usa en ningun modelo.
- **El clustering de jugadores no tiene la posicion oficial como
  ground truth** (no estaba en los datos de origen), asi que los arquetipos
  se validan indirectamente (separacion de porteros) en vez de contra una
  etiqueta real.

## Fuente y licencia de los datos

Los datos originales proceden de los informes publicos FIFA PMSR. Se
redistribuyen aqui en forma de estadisticas agregadas/derivadas con fines
educativos y de portfolio — ver la nota en [`LICENSE`](LICENSE). El codigo
de este repositorio esta bajo licencia MIT.
