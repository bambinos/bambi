# Familias con respuesta escalar y parámetros vectoriales

Este spec cubre las seis familias incorporadas con una respuesta escalar por
observación y al menos un parámetro vectorial. También incluye un caso de
Exponencial con riesgos competitivos, donde `risks()` agrega un eje de causas
a los parámetros del modelo. Para la organización y las referencias PyMC, usar
la [guía de tests](../../../README.md) y el
[spec de las familias escalares](../../../TODO.md).

Categorical es la familia representativa para los términos cuyos coeficientes
tienen un eje de categorías. La primera tanda propone **11 modelos**. El
[catálogo gaussiano](../../../../tests_gaussian_models.md) ya cubre muchas
variantes de cada término. Acá interesa comprobar cómo se combinan las
columnas de diseño, los niveles de grupo y las categorías de la respuesta.
Cumulative cubre el caso de un predictor escalar que se combina con un vector
de cortes. En las demás ordinales, concentrar los casos en cómo se obtienen
las probabilidades a partir de sus parámetros.

## Criterio de implementación

- Usar una clase que herede de `ModelComparison` por fila de la tabla.
  Comparar los datos registrados, los priors, las determinísticas, las
  dimensiones, las coordenadas y la likelihood. Marcar cada fila cuando pase
  su comparación.
- Preparar las categorías en un orden explícito. Usar cuatro niveles donde
  importe distinguir el eje completo, el reducido y los cortes. Para el
  caso binario, filtrar las filas y quitar los niveles sin observaciones.
- Construir las referencias con PyMC a partir de los datos y la fórmula.
  Se pueden reutilizar las transformaciones de Formulae para obtener las
  bases de los predictores. Escribir por separado la codificación de la
  respuesta, la combinación de coeficientes y la conversión a probabilidades.
- Verificar los nombres y el orden de las coordenadas además de las formas.
  La observación categórica u ordinal es un entero por fila y `p` contiene
  las `K` probabilidades. Una dimensión de coeficientes puede corresponder a
  `K - 1` categorías, a `K - 1` cortes o a un conjunto reducido de cortes,
  según el parámetro.

## Datos

- Para Categorical, partir de `data_n100`. Usar `cat4` como respuesta `y`
  con un orden como `P, M, O, N`, `y2` y `y3` como `x` y `z`, y `b1`
  como factor numérico `f`. Preparar un factor `g` de cuatro niveles, un
  `site` con los niveles de `cat5` y varios ítems por sitio. Si se simulan
  columnas nuevas, mantener fijas sus asignaciones y garantizar que todos
  los niveles previstos estén representados.
- Para el primer caso de Cumulative, reutilizar `data_inhaler`, con
  `rating` ordenada de 1 a 4. Para los demás casos ordinales se puede usar
  la fixture de cuatro niveles y declarar su orden como parte de los datos.
- Para riesgos competitivos, reutilizar `competing_risks_nonlinear_data`
  de [`tests.helpers`](../../../../tests/helpers.py). Tiene eventos de dos
  causas y observaciones censuradas a la derecha.

## `categorical`

Archivo `test_family_categorical.py`. Con `K` niveles, el predictor tiene
`K - 1` logits. La referencia debe anteponer un logit cero para el primer
nivel de la respuesta y aplicar softmax sobre el eje de categorías. Los
datos observados son los códigos de los niveles en ese mismo orden.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ 1`, con cuatro niveles en orden no alfabético | Prior vectorial del intercepto, primer nivel como referencia y repetición de las `K` probabilidades en todas las filas. Comparar los códigos observados con el orden declarado. |
| [x] | `y ~ 0`, con dos niveles | El predictor nulo produce probabilidades uniformes. Comprobar que el eje reducido conserva una categoría y la likelihood recibe dos probabilidades por fila. |
| [x] | `y ~ x * T(f, ref=1) + z`, con `categorical="f"` y centrado | Contraste del factor numérico, interacción y priors por defecto. Comparar las matrices centradas y la corrección del intercepto para cada categoría. |
| [x] | `y ~ 0 + S(f):S(g)`, con `categorical="f"` y un prior explícito | Contrastes de suma y ejes de los dos factores en el término. Usar escalas distintas en un tensor de forma `(2, 4, 3)` y verificar el orden con que se aplanan los ejes de los factores para el producto matricial. |
| [x] | `y ~ 0 + poly(x, 2)`, con aliases | Las columnas de la base y los logits reducidos forman dos ejes distintos de coeficientes. Aplicar `set_alias({"y": "choice", "p": "probability", "poly(x, 2)": "curve"})` y comprobar los nombres registrados y las coordenadas que usa cada variable. |
| [x] | `y ~ x + (1 + x \| site)`, con la ruta por índices | Interceptos y pendientes grupales no centrados. Comparar los hiperpriors con eje de categoría, la selección de coeficientes por sitio y la suma del efecto común con el grupal. |
| [x] | `y ~ 0 + C(f) + (0 + C(f) \| site) + (1 \| item)`, con `SPARSE_DOT=True` | Factor completo y dos términos grupales cruzados. Usar un prior Normal con hiperprior de escala y `noncentered=False` para `C(f)\|site`, y mantener no centrado el intercepto por ítem. Comparar el orden de los bloques sparse y de los coeficientes de sitio, nivel del factor y categoría. |
| [x] | `y ~ x + (1 \| site) + (1 \| site:item)` | En la ruta por índices, el término anidado registra ejes para sitio, ítem y categoría. Verificar cómo se aplanan sitio e ítem para recuperar la fila de coeficientes que corresponde a cada observación. |
| [x] | `y ~ 0 + hsgp(x, by=g, m=5, c=1.5)` | Una función por nivel de `g` y categoría reducida. Comparar la base, la covarianza compartida, los pesos por base, grupo y categoría, y la selección de la curva por fila antes del softmax. |
| [x] | `y ~ z + offset(x) + nl(curve)`, con `curve ~ 0 + x + (1 \| site)` y `nlpars=("curve",)` | La curva modelizada es escalar por fila. Verificar cómo se suma, junto con el offset conocido, al predictor con eje de categorías antes de anteponer el logit de referencia. |
| [x] | `y ~ x + z`, con `dropna=True` y faltantes en `y` y `z` en filas distintas | Alinear códigos, covariables y probabilidades sobre las mismas filas completas. Verificar que el centrado y los priors automáticos se calculen con las filas retenidas y que se conserve el orden de los niveles de `y`. |

## Intercepto en las ordinales

En las cinco familias ordinales, construir el caso logit básico con
`1 +` explícito en la fórmula de la respuesta y con `0 +` en una segunda
construcción. Comprobar que la primera emita el aviso
`The intercept is omitted in ordinal families` y que ambas tengan el
mismo grafo y las mismas coordenadas que la referencia PyMC. Verificar que
el predictor principal quede sin `Intercept` y conserve los contrastes de
los factores. En `osm`, esta omisión corresponde al predictor de `p`;
los interceptos por categoría de `alpha` siguen en el modelo.

## `cumulative`

Archivo `test_families_ordinal.py`. El predictor `eta` es escalar por fila.
Con cortes `tau`, calcular `F(tau - eta)` y obtener las probabilidades con
las diferencias entre acumuladas, incluidos los extremos de la escala.
La likelihood recibe `p` en `pm.Categorical`.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `rating ~ 1 + period` y `rating ~ 0 + period`, con `data_inhaler` y priors por defecto | Verificar el aviso y la equivalencia de ambos grafos. El prior Normal de cortes tiene transformación ordenada. Con cuatro niveles y escalado automático, comparar `mu=[-2, 0, 2]`, `sigma=1` y las coordenadas `1->2`, `2->3`, `3->4`. |
| [x] | `y ~ 0`, dos niveles, enlace probit y prior Normal ordenado explícito para `threshold` | Un solo corte y dos probabilidades. Construir la acumulada con la CDF Normal y verificar su difusión a las observaciones cuando el predictor es cero. |
| [x] | `y ~ 0 + x` y `threshold ~ 0 + z + (1 \| site)`, con un faltante solo en `z` y `dropna=True` | El primer corte es libre y los incrementos restantes se transforman con softplus antes de la suma acumulada. Comparar los efectos de sitio por corte y la alineación del predictor principal, los cortes por fila y la respuesta. |
| [x] | `y ~ 0 + g + cr(x, df=5, by=g)` | Verificar la base y los términos de penalización por nivel de `g`, la selección de la curva por fila y su aporte al predictor escalar antes de combinarlo con los cortes. |

## `acat`

Archivo `test_families_ordinal.py`. Para cada par adyacente,
`q_k = F(eta - tau_k)` y `p_{k+1} / p_k = q_k / (1 - q_k)`.
Las sumas acumuladas de log odds se agregan después de un log peso inicial
cero y se normalizan con softmax.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ 1 + x` y `y ~ 0 + x`, enlace logit y priors por defecto | Verificar el aviso y la equivalencia. Con logit, `eta - tau` ya son log odds adyacentes. Comparar los cortes, la suma acumulada sobre el eje correcto y las `K` probabilidades. |
| [x] | `y ~ 0 + x` y `threshold ~ 0 + z`, enlace probit para `p` | Calcular primero `q` con la CDF Normal y convertir a log odds. Cada fila usa sus propios cortes y produce un vector normalizado. |

## `cratio`

Archivo `test_families_ordinal.py`. `q_k = F(eta - tau_k)` es la probabilidad de
continuar más allá de `k` dado que se alcanzó esa categoría. La masa en
`k` es el producto de las continuaciones anteriores por `1 - q_k`. La
última categoría recibe el producto de todas las continuaciones.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ 1 + x` y `y ~ 0 + x`, enlace logit y priors por defecto | Verificar el aviso y la equivalencia. Comparar `1 - q_1`, las masas intermedias y la masa final, además del signo del predictor y la coordenada de los cortes. |
| [x] | `y ~ 0` y `threshold ~ 0 + z`, enlace cloglog para `p` | Con predictor nulo, las probabilidades de continuación dependen de `-tau` por fila. El enlace asimétrico permite distinguir una inversión de signo de un cambio en la convención de continuación. |

## `sratio`

Archivo `test_families_ordinal.py`. `q_k = F(tau_k - eta)` es la probabilidad de
detenerse en `k` dado que se alcanzó esa categoría. La masa en `k` combina
`q_k` con el producto de los `1 - q_j` anteriores. La última categoría
recibe el producto de todos los `1 - q_j`.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ 1 + x` y `y ~ 0 + x`, enlace logit y priors por defecto | Verificar el aviso y la equivalencia. Comparar las probabilidades de detención y los productos de supervivencia, con sus cortes en el orden de la respuesta. |
| [x] | `y ~ 0 + x`, enlace probit y prior Normal con medias distintas por corte | Verificar la CDF Normal, la correspondencia entre cada media del prior y su corte, y la masa residual que completa el vector de probabilidades. |

## `osm`

Archivo `test_families_ordinal.py`. Usar cuatro niveles. `alpha` contiene `K - 1`
interceptos y se completa con `alpha_1 = 0`. `delta` contiene `K - 1`
incrementos que suman uno. En la fórmula de `delta`, los coeficientes tienen
`K - 2` entradas y se antepone un logit cero antes del softmax. Construir
`phi` con un cero, las sumas acumuladas de `delta` salvo la última, y un
uno. Las probabilidades son el softmax de `alpha + phi * eta`.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ 1 + x` y `y ~ 0 + x`, priors por defecto | Verificar el aviso y la equivalencia. Comparar la Normal de `alpha`, la Dirichlet de `delta`, sus ejes y el aporte de `phi` a los logits de las `K` categorías. |
| [x] | `y ~ 0 + x`, `alpha ~ 1 + z` y `delta ~ 0 + z` | `alpha` y `delta` varían por observación. Comparar las `K - 2` coordenadas de los coeficientes de `delta`, los `K - 1` incrementos después del softmax y el ensamblado con `eta` por fila. |
| [x] | `y ~ 0`, con priors explícitos de medias distintas para `alpha` y concentraciones distintas para `delta` | Con predictor cero, los logits dependen de los interceptos de categoría. Comparar los priors registrados y la difusión del vector de probabilidades a todas las filas. |

## Exponencial con riesgos competitivos

Archivo `test_competing_risks.py`. La respuesta observada tiene un tiempo
por fila. El eje adicional de `mu` recorre las causas, y su coordenada se
deriva del argumento `cause` de la fórmula.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [ ] | `risks(time, status, cause) ~ x` con `family="exponential"` | Dos causas, eventos de ambas y censura derecha. Comparar códigos de estado y causa, coordenadas ordenadas y `lam = 1 / mu` por fila y causa. Construir el logp simbólico de la observación con la densidad de la causa del evento y la supervivencia de las otras causas. Para la censura derecha, usar la supervivencia de todas las causas. |

## Límites encontrados al armar los casos

- `y ~ g + cr(x, df=5, by=g)` con Categorical falla con
  `NotImplementedError` porque el backend de smooths requiere un predictor
  escalar. El caso con `cr()` está en Cumulative, donde sí se construye.
- `weighted(y_code, w) ~ x` con Categorical y códigos enteros pierde el
  eje de niveles que necesita el intercepto. La prueba de construcción
  queda pendiente de que la respuesta ponderada conserve esos niveles.
- En las pruebas de construcción, pasar un array directamente como prior
  fijo de `threshold`, `alpha` o `delta` dio `ValueError`. Los casos
  propuestos usan priors con argumentos vectoriales o fórmulas auxiliares.

## Entrega

Empezar por Categorical y Cumulative. Ejecutar cada archivo y después
`pixi run -e dev pytest tests3`. Al implementar riesgos competitivos,
usar una comparación específica del logp si la canonicalización compartida
no alcanza. Registrar las fórmulas que revelen un bloqueo concreto.
