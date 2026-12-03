# Familias con respuesta escalar y parámetros escalares

Spec de construcción para
`integration/construction/scalar_response_scalar_parameters/`. Seguir la
[guía de tests](README.md) para escribir las referencias y ejecutar las
verificaciones. Los nombres entre comillas invertidas son las claves de familia
que acepta `bmb.Model`.

El alcance incluye las 34 familias incorporadas que tienen `RESPONSE_NDIM = 0`
y `ndim = 0` para todos los parámetros declarados de la likelihood. Las
dimensiones se cuentan por observación. Un parámetro con fórmula propia puede
variar entre filas y seguir siendo escalar.

Categorical y las ordinales con probabilidades o puntos de corte vectoriales
pertenecen a `scalar_response_vector_parameters/`. Multinomial y
Dirichlet-multinomial pertenecen a `vector_response_vector_parameters/`.
Ordered Beta pertenece a esta carpeta porque sus dos cortes se representan con
los parámetros escalares `cut0` y `logdelta`.

## Criterio de implementación

Las casillas indican casos implementados en `tests3`. Los tests de la suite
anterior sirven para consultar datos y comportamiento. Marcar cada caso cuando
su comparación Bambi–PyMC pase.

Cada fila propone un modelo y especifica qué comparar. Los modelos simples
pueden usar una respuesta `y` y covariables `x` y `z` tomadas de fixtures
existentes. Preparar respuestas compatibles con el soporte de la familia.
Elegir valores fijos y priors explícitos adecuados durante la implementación.

La cobertura amplia de términos está en Gaussiana. Agregar pocas variantes por
familia, según su traducción a PyMC. Repartir parámetros fijos, priors directos y
fórmulas auxiliares entre los casos propuestos. Evitar el producto cartesiano
entre links, parámetros y tipos de término.

En todos los casos, heredar de `ModelComparison` y comparar los datos, priors,
determinísticas, dimensiones, coordenadas y likelihood del grafo de referencia.
Los nombres de clase y los comentarios deben describir las features cubiertas.
Los archivos por familia se llaman `family_<clave>.py`. Las familias de cura
comparten `test_families_cure.py`.

Consultar la implementación vigente al empezar cada familia.

- [Familias y parámetros](../bambi/families/builtin.py)
- [Likelihoods, links y priors por defecto](../bambi/defaults/families.py)
- [Conversión de parámetros y predictores](../bambi/backend/pymc/transform/builtin.py)
- [Distribuciones personalizadas](../bambi/backend/pymc/utils.py)
- [Construcción de la respuesta](../bambi/backend/pymc/terms/response.py)

La referencia puede reutilizar transformaciones de datos y bases, y los
constructores personalizados cuando se comprueba cómo se invocan. Escribir
explícitamente las conversiones de parámetros propias de cada familia en PyMC.
Para verificar la definición de una distribución personalizada, comparar un logp
simbólico construido a partir de su especificación. El comparador común
normaliza las `CustomDist` con un grafo generativo simbólico. Para las demás,
hacer la comparación del logp en el test de la familia que la necesita.

## Familias ya implementadas

### `gaussian`

Archivo `test_family_gaussian.py`. Es la familia representativa de esta superfamilia.

- [x] Términos comunes y grupales, contrastes e interacciones, centrado y priors.
- [x] Parámetros auxiliares modelizados, smooths, HSGP y expresiones nonlinear.
- [x] Mecanismos de observación, offsets, restricciones, aliases y datos faltantes.
- [x] Likelihood y link personalizados, priors conjuntos y parámetros conocidos.

Mantener esta cobertura como referencia para las otras familias.

### `t`

Archivo `test_family_t.py`. Parámetros `mu`, `sigma` y `nu`. Links por defecto
identidad, log y log.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ 1`, `nu` y `sigma` fijos | Ambos valores llegan a `pm.StudentT` como parámetros fijos. |
| [x] | `y ~ 1`, priors por defecto | `nu ~ Gamma(2, 0.1)`, escala residual HalfStudentT y escalado del intercepto. |
| [x] | `y ~ x`, `sigma ~ z`, `nu` fijo | Link log de la escala y grados de libertad constantes. |
| [x] | `y ~ x`, `nu ~ z`, `sigma` fija | Link log de los grados de libertad y escala constante. |
| [x] | `y ~ x`, `sigma ~ z`, `nu ~ z` | Predictores y priors separados para ambos parámetros auxiliares. |

## Respuestas binarias y conteos

### `bernoulli`

Archivo `test_family_bernoulli.py`. Parámetro `p`, link por defecto logit.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, respuesta numérica 0/1 | Conversión a probabilidad con logit, likelihood `pm.Bernoulli` y priors automáticos propios de respuesta binaria. |
| [x] | Respuesta categórica binaria con éxito explícito | Selección del nivel de éxito y codificación de los datos observados. Usar la sintaxis de indexación de respuesta que admite Bambi. |
| [x] | `y ~ x`, respuesta categórica con orden no alfabético | El primer nivel del orden declarado se codifica como éxito. Comparar los datos y las coordenadas completas y reducidas. |
| [x] | `y ~ 0 + x`, link probit | Ausencia de intercepto, prior automático de la pendiente y aplicación del enlace alternativo. |

### `binomial`

Archivo `test_family_binomial.py`. Parámetro `p`, link por defecto logit. El número
de ensayos `n` viene de la respuesta.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `prop(successes, trials) ~ x`, ensayos por fila | Éxitos observados y `n` alineados, enlace logit y argumentos de `pm.Binomial`. |
| [x] | `prop(successes, 10) ~ x`, link cloglog | Total literal, enlace alternativo y broadcasting sobre observaciones. |

### `beta_binomial`

Archivo `test_family_beta_binomial.py`. Parámetros `mu` y `kappa`, links logit y
log. El total `n` viene de la respuesta.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `prop(successes, trials) ~ x`, prior por defecto de `kappa` | `alpha = mu * kappa`, `beta = (1 - mu) * kappa` y `n` por fila en `pm.BetaBinomial`. |
| [x] | Misma respuesta, `kappa` fija | La precisión fija entra en ambas conversiones. |
| [x] | Misma respuesta, `kappa ~ z` | Precisión por observación con link log y correspondencia entre las filas de los parámetros y los ensayos. |

### `poisson`

Archivo `test_family_poisson.py`. Parámetro `mu`, link por defecto log.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x` | Media positiva por exponenciación, conteos enteros y paso directo de `mu` a `pm.Poisson`. |
| [x] | `y ~ x + offset(log(exposure))` | Offset conocido con coeficiente uno, sumado antes del link log. |
| [x] | `y ~ x`, link identidad con priors de soporte adecuado | Paso de la media por el enlace alternativo. |

### `negativebinomial`

Archivo `test_family_negativebinomial.py`. Parámetros `mu` y `alpha`, ambos con
link log por defecto.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, prior por defecto de `alpha` | Media y dispersión llegan a `pm.NegativeBinomial(mu, alpha)`, con el prior HalfCauchy esperado. |
| [x] | `y ~ x`, `alpha` fija | Dispersión conocida y media modelizada. |
| [x] | `y ~ x`, `alpha ~ z` | Dispersión positiva por fila y priors resueltos en el componente correcto. |

## Respuestas continuas

### `beta`

Archivo `test_family_beta.py`. Parámetros `mu` y `kappa`, links logit y log.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, prior por defecto de `kappa` | Respuesta en (0, 1), `alpha = mu * kappa` y `beta = (1 - mu) * kappa` en `pm.Beta`. |
| [x] | `y ~ x`, `kappa` fija, link probit para `mu` | Media en (0, 1) y conversión con precisión fija. |
| [x] | `y ~ x`, `kappa ~ z`, links `{"mu": "logit", "kappa": "logexpm1"}` | Aplicar softplus al predictor de precisión antes de calcular `alpha` y `beta` por fila. |

### `exponential`

Archivo `test_family_exponential.py`. Parámetro `mu`, link por defecto log.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x` | La media modelizada se convierte en tasa `lam = 1 / mu` para `pm.Exponential`. |
| [x] | `censored(y, status) ~ x`, censura derecha y lecturas exactas | La misma conversión de tasa dentro de `pm.Censored`, con estados y tiempos alineados. |

### `gamma`

Archivo `test_family_gamma.py`. Parámetros `mu` y `alpha`, links por defecto
inverse y log.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, prior por defecto de `alpha` | Inverso del predictor para `mu` y `sigma = mu / sqrt(alpha)` al invocar `pm.Gamma`. Elegir priors que permitan una media positiva. |
| [x] | `y ~ x`, `alpha` fija y link log para `mu` | Conversión de media y forma a los argumentos de PyMC con forma conocida. |
| [x] | `y ~ x`, `alpha ~ z`, links log | La escala que recibe PyMC depende de las dos fórmulas. |

### `wald`

Archivo `test_family_wald.py`. Parámetros `mu` y `lam`, links inverse_squared y
log.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, prior por defecto de `lam` | `mu = 1 / sqrt(eta)`, prior HalfCauchy y argumentos de `pm.Wald`. Mantener positivo el predictor. |
| [x] | `y ~ x`, `lam` fija, link log para `mu` | Media y parámetro de forma conocidos en las posiciones correctas. |
| [x] | `y ~ x`, `lam ~ z`, links log | Parámetro de forma modelizado por fila. |

### `weibull`

Archivo `test_family_weibull.py`. Parámetros `mu` y `alpha`, links log.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, prior por defecto de `alpha` | La media se convierte en escala `beta = mu / gamma(1 + 1 / alpha)` en `pm.Weibull`. |
| [x] | `y ~ x`, `alpha` fija | La conversión usa la forma fija. |
| [x] | `y ~ x`, `alpha ~ z` | Conversión por observación cuando media y forma varían. |

### `weibull_ph`

Archivo `test_family_weibull_ph.py`. Parámetros `lam` y `alpha`, links log.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, prior por defecto de `alpha` | El predictor corresponde a `lam` y la escala PyMC es `beta = lam ** (-1 / alpha)`. |
| [x] | `y ~ x`, `alpha` fija | Conversión de riesgos proporcionales con forma conocida. |
| [x] | `y ~ x`, `alpha ~ z` | Dependencia de la escala PyMC respecto de ambas fórmulas. |

### `lognormal`

Archivo `test_family_lognormal.py`. Parámetros `mu` y `sigma`, links identidad y
log. `mu` representa la localización de log(Y).

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, prior por defecto de `sigma` | Localización y escala logarítmicas llegan directamente a `pm.LogNormal`. |
| [x] | `y ~ x`, `sigma` fija | Escala logarítmica fija con predictor de localización. |
| [x] | `y ~ x`, `sigma ~ z` | Fórmula auxiliar con link log y broadcasting por fila. |

### `loglogistic`

Archivo `test_family_loglogistic.py`. Parámetros `mu` y `alpha`, links identidad
y log. Log(Y) tiene localización `mu` y escala `alpha`.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, prior por defecto de `alpha` | Constructor LogLogistic y logp simbólico que incluye el jacobiano `-log(y)`. |
| [x] | `y ~ x`, `alpha` fija | Escala logística fija. |
| [x] | `y ~ x`, `alpha ~ z` | Escala positiva por observación y parámetros del logp alineados. |

### `laplace`

Archivo `test_family_laplace.py`. Parámetros `mu` y `b`, links identidad y log.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, prior por defecto de `b` | Localización y escala llegan a `pm.Laplace`, con HalfNormal para `b`. |
| [x] | `y ~ x`, `b` fija | Escala conocida. |
| [x] | `y ~ x`, `b ~ z` | Fórmula de escala con link log. |

### `asymmetriclaplace`

Archivo `test_family_asymmetriclaplace.py`. Parámetros declarados `mu`, `b` y
`kappa`, links identidad, log y log.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, priors por defecto de `b` y `kappa` | Argumentos de `pm.AsymmetricLaplace`, con sus parametrizaciones de escala y asimetría. |
| [x] | `y ~ x`, `b` fija y `kappa ~ z` | Link log y resolución del predictor de asimetría. |
| [x] | `y ~ x`, `b ~ z` y `kappa` fija | Fórmula de escala y asimetría conocida. |

La clave `q` aparece en los metadatos de la clase, pero la likelihood incorporada
declara `mu`, `b` y `kappa`. Seguir la interfaz declarada al elegir los casos.

### `exgaussian`

Archivo `test_family_exgaussian.py`. Parámetros `mu`, `sigma` y `nu`, links
identidad, log y log. `nu` es la media del componente exponencial.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, priors por defecto de `sigma` y `nu` | Paso directo a `pm.ExGaussian` y dos priors HalfNormal. |
| [x] | `y ~ x`, `sigma` fija y `nu ~ z` | Media del componente exponencial modelizada con log. |
| [x] | `y ~ x`, `sigma ~ z` y `nu` fija | Escala normal modelizada y componente exponencial fijo. |

### `vonmises`

Archivo `test_family_vonmises.py`. Parámetros `mu` y `kappa`, links identidad
y log.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, prior por defecto de `kappa` | Likelihood circular `pm.VonMises` y prior efectivo `HalfStudentT(nu=4, sigma=1)` con `auto_scale=True`. |
| [x] | `y ~ x`, `kappa` fija | Concentración conocida y media angular. |
| [x] | `y ~ x`, `kappa ~ z` | Concentración positiva por fila con link log. |

## Hurdle y cero infladas

En estas familias `psi` es la probabilidad de entrar al componente de conteo o
continuo. En las hurdle, el componente positivo está truncado en cero. En las
cero infladas, el componente base conserva su propia masa en cero. Usar datos que
incluyan ceros y valores positivos.

### `hurdle_poisson`

Archivo `test_family_hurdle_poisson.py`. Parámetros `mu` y `psi`, links log y
logit.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, prior Beta por defecto de `psi` | `pm.HurdlePoisson`, truncación del componente positivo y convención de `psi`. |
| [x] | `y ~ x`, `psi ~ z` | Probabilidad del componente positivo por observación, con link logit. |
| [x] | `y ~ x`, `psi` fija | Parámetro de mezcla conocido en la likelihood. |

### `hurdle_negativebinomial`

Archivo `test_family_hurdle_negativebinomial.py`. Parámetros `mu`, `alpha` y
`psi`, links log, log y logit.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, priors por defecto | Paso de media, dispersión y mezcla a `pm.HurdleNegativeBinomial`. |
| [x] | `y ~ x`, `alpha ~ z`, `psi ~ z` | Dispersión y mezcla modelizadas con sus propios links y priors. |
| [x] | `y ~ x`, `alpha` y `psi` fijas | Parámetros auxiliares conocidos dentro de la mezcla. |

### `hurdle_gamma`

Archivo `test_family_hurdle_gamma.py`. Parámetros `mu`, `alpha` y `psi`,
links log, log y logit.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, priors por defecto | `sigma = mu / sqrt(alpha)` y `psi` en `pm.HurdleGamma`. |
| [x] | `y ~ x`, `alpha ~ z`, `psi ~ z` | Conversión de la escala por observación y predictor de mezcla. |
| [x] | `y ~ x`, `alpha` y `psi` fijas | Conversión con forma y mezcla conocidas. |

### `hurdle_lognormal`

Archivo `test_family_hurdle_lognormal.py`. Parámetros `mu`, `sigma` y `psi`,
links identidad, log y logit.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, priors por defecto | Localización logarítmica y argumentos de `pm.HurdleLogNormal`. |
| [x] | `y ~ x`, `sigma ~ z`, `psi ~ z` | Escala logarítmica y mezcla modelizadas en componentes separados. |
| [x] | `y ~ x`, `sigma` y `psi` fijas | Ambos parámetros conocidos en la mezcla. |

### `zero_inflated_poisson`

Archivo `test_family_zero_inflated_poisson.py`. Parámetros `mu` y `psi`,
links log y logit.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, prior por defecto de `psi` | `pm.ZeroInflatedPoisson`, incluidos los ceros del componente Poisson. |
| [x] | `y ~ x`, `psi ~ z` | Mezcla modelizada con logit y media con log. |
| [x] | `y ~ x`, `psi` fija | Probabilidad conocida del componente Poisson. |

### `zero_inflated_negativebinomial`

Archivo `test_family_zero_inflated_negativebinomial.py`. Parámetros `mu`,
`alpha` y `psi`, links log, log y logit.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, priors por defecto | Argumentos de `pm.ZeroInflatedNegativeBinomial` y masa base en cero. |
| [x] | `y ~ x`, `alpha ~ z`, `psi ~ z` | Dispersión y mezcla por fila con sus respectivos enlaces. |
| [x] | `y ~ x`, `alpha` y `psi` fijas | Auxiliares conocidos y media modelizada. |

### `zero_inflated_binomial`

Archivo `test_family_zero_inflated_binomial.py`. Parámetros `p` y `psi`,
ambos con link logit. `n` viene de la respuesta.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `prop(successes, trials) ~ x`, prior por defecto de `psi` | `n` por fila y argumentos `p` y `psi` de `pm.ZeroInflatedBinomial`. |
| [x] | Misma respuesta, `psi ~ z` | Predictores distintos para probabilidad binomial y mezcla. |
| [x] | `prop(successes, 10) ~ x`, `psi` fija | Total literal y mezcla conocida. |

## Familias Beta con masa en los extremos

Preparar respuestas con 0, 1 y valores interiores. Los parámetros de mezcla y
los cortes siguen siendo escalares por observación.

### `zero_one_inflated_beta`

Archivo `test_family_zero_one_inflated_beta.py`. Parámetros `mu`, `kappa`,
`zoi` y `coi`, links logit, log, logit y logit.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, auxiliares con priors por defecto | Logp con masa en cero `zoi * (1 - coi)`, masa en uno `zoi * coi` e interior `(1 - zoi) * Beta(mu*kappa, (1-mu)*kappa)`. |
| [x] | `y ~ x`, `zoi ~ z`, `coi ~ z`, `kappa` fija | Predictores de inflación y probabilidad condicional de uno, con precisión conocida. |
| [x] | `y ~ x`, `kappa ~ z`, `zoi` y `coi` fijas | Precisión modelizada y masas conocidas en los extremos. |

### `ordered_beta`

Archivo `test_family_ordered_beta.py`. Parámetros `mu`, `kappa`, `cut0` y
`logdelta`, links logit, log, identidad e identidad.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, auxiliares con priors por defecto | Conversión `c0 = cut0`, `c1 = cut0 + exp(logdelta)` y argumentos del logp OrderedBeta. |
| [x] | `weighted(y, w) ~ x`, `kappa ~ z`, `cut0` y `logdelta` fijos | Con precisión por fila y cortes conocidos, verificar que cada peso multiplique el logp correspondiente a un cero, un uno o un valor interior. |
| [x] | `y ~ x`, `cut0 ~ z`, `logdelta ~ z`, `kappa` fija | Cortes ordenados por observación y difusión de sus valores en la likelihood. |

Para la referencia del logp, con `eta = logit(mu)`, usar
`P(0) = sigmoid(c0 - eta)`, `P(1) = sigmoid(eta - c1)` y la probabilidad
interior restante multiplicada por la densidad Beta. La conversión a cortes
ordenados debe ser explícita en la referencia PyMC.

## Familias cure

Los seis grupos de casos y sus helpers están en
[`test_families_cure.py`](integration/construction/scalar_response_scalar_parameters/test_families_cure.py).

`cure` es la probabilidad de no experimentar el evento. Los tiempos de los
sujetos curados tienen masa en infinito. Para censura derecha en un tiempo
finito, la supervivencia es `cure + (1 - cure) * S_base(t)`. Los parámetros del
componente base conservan el significado de la familia correspondiente.

Cada familia necesita un caso básico que compruebe su traducción particular.
Repartir las fórmulas auxiliares entre las familias como se indica debajo.
En los casos que verifican la masa en infinito, incluir al menos una observación
`+inf` y un tiempo finito. El logp de un evento finito es
`log(1 - cure) + logp_base(t)`, y en `+inf` es `log(cure)`.
Los casos censurados deben incluir eventos exactos y observaciones censuradas a
la derecha. Comparar el logp simbólico de la observación censurada en el test del
caso y usar una referencia PyMC que exprese la supervivencia de la mezcla.

### `cure_exponential`

Parámetros `mu` y `cure`, links log y logit.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, prior por defecto de `cure` | `lam = 1 / mu`, prior Beta de cura y logp de mezcla para eventos finitos y masa en infinito. |
| [x] | `censored(y, status) ~ x`, `cure ~ z` | Tasa y cura por fila, con la supervivencia de mezcla en la censura derecha. |
| [x] | `y ~ x`, `cure` fija | Probabilidad de cura conocida y conversión a tasa. |

### `cure_gamma`

Parámetros `mu`, `alpha` y `cure`, links log, log y logit.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, priors por defecto | Conversión `sigma = mu / sqrt(alpha)` y mezcla de cura. |
| [x] | `censored(y, status) ~ x`, `alpha ~ z`, `cure ~ z` | Forma y cura por observación, enlaces y supervivencia de mezcla. |
| [x] | `y ~ x`, `alpha` y `cure` fijas | Conversión Gamma con auxiliares conocidos. |

### `cure_lognormal`

Parámetros `mu`, `sigma` y `cure`, links identidad, log y logit.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, priors por defecto | Localización y escala logarítmicas del componente base, con mezcla de cura. |
| [x] | `censored(y, status) ~ x`, `sigma ~ z`, `cure` fija | Escala por fila y supervivencia lognormal con cura conocida. |

### `cure_loglogistic`

Parámetros `mu`, `alpha` y `cure`, links identidad, log y logit.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, priors por defecto | Logp de mezcla con componente LogLogistic y su jacobiano. |
| [x] | `censored(y, status) ~ x`, `cure ~ z`, `alpha` fija | Cura por fila y supervivencia log-logística con escala conocida. |

### `cure_weibull`

Parámetros `mu`, `alpha` y `cure`, links log, log y logit.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, priors por defecto | `beta = mu / gamma(1 + 1 / alpha)` dentro de la mezcla de cura. |
| [x] | `censored(y, status) ~ x`, `alpha ~ z`, `cure ~ z` | Conversión de la escala y probabilidad de cura por fila antes de la censura. |

### `cure_weibull_ph`

Parámetros `lam`, `alpha` y `cure`, links log, log y logit.

| Estado | Modelo | Qué verificar |
| --- | --- | --- |
| [x] | `y ~ x`, priors por defecto | Parent `lam` y escala `beta = lam ** (-1 / alpha)` dentro de la mezcla. |
| [x] | `censored(y, status) ~ x`, `alpha` fija, `cure ~ z` | Riesgos proporcionales con forma conocida y cura por fila. |

## Entrega de cada familia

Actualizar las casillas de este spec al completar los casos. Si un caso revela
una limitación de la API, dejar registrada la fórmula intentada y el bloqueo
concreto. Mantener la referencia independiente para que pueda detectar un fallo
en la traducción de parámetros.

Ejecutar el archivo de la familia y después `pixi run -e dev pytest tests3`.
Aplicar las convenciones de formato, cachés y reporte del README y de
`AGENTS.md`.
