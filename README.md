# Detección de la Enfermedad de Parkinson a partir de la vocal sostenida /a/

Código y archivos de reproducción del trabajo de grado de Juliana Sarria (Universidad del Valle). El trabajo clasifica registros de la vocal /a/ sostenida en EP (Enfermedad de Parkinson) y noEP (controles sanos), con modelos superficiales (SVM y Random Forest) y redes profundas (CNN y MobileNetV2).

## Estructura

| Carpeta o archivo | Contenido |
|---|---|
| `NOTEBOOKS/` | Cuadernos de Google Colab de cada etapa (ver tabla de abajo) |
| `DATOS/` | Características acústicas, particiones de validación y puntajes |
| `RESULTADOS/` | Métricas por pliegue y predicciones de cada experimento |
| `sistema_final.py` | Módulo del sistema final: audio WAV a dictamen EP / noEP / No concluyente |

## Cuadernos

| Cuaderno | Qué hace |
|---|---|
| `PREPROCESAMIENTO.ipynb` | Etapa 1: remuestreo, offset DC, reducción de ruido, silencios, recorte a 1,5 s y normalización |
| `EXTRACCIÓN DE CARACTERISTICAS.ipynb` | Etapa 2: 18 características acústicas por audio y espectrogramas de mel |
| `CLASIFICACIÓN_SHALLOW.ipynb` | Etapa 3A: SVM y Random Forest con un recorte por audio |
| `CLASIFICACION_SHALLOW_multiventana.ipynb` | SVM y Random Forest con varias ventanas de 1,5 s por audio |
| `CLASIFICACION_DEEP.ipynb`, `CLASIFICACION_DEEP_v3.ipynb` | Etapa 3B: CNN y MobileNetV2 con un recorte (v3: con búsqueda de hiperparámetros) |
| `CLASIFICACION_DEEP_multiventana.ipynb` | CNN y MobileNetV2 con varias ventanas |
| `SHALLOW_classweight_youden.ipynb` | Modelos superficiales con `class_weight` y umbral de Youden |
| `DEEP_params_costo_aumento.ipynb` | Parámetros, costo computacional y aumento de datos |
| `Sistema_final.ipynb` | Genera `sistema_final.py`, entrena el modelo final y evalúa el sistema |
| `Rechazo_riesgo_cobertura.ipynb` | Opción de rechazo: riesgo frente a cobertura |
| `Obs14_delta_Platt_umbral.ipynb` | Verificación del umbral δ y de la calibración de Platt |
| `Tablas_anexo_por_pliegue.ipynb` | Tablas por pliegue del Anexo |
| `Obs8_Obs10_pruebas_y_correlacion.ipynb` | Mann-Whitney con Holm, delta de Cliff y correlación recorte frente a ventanas |
| `Obs3b_Obs7b_correlacion_y_curvas.ipynb` | Correlación entre características y curvas de entrenamiento |
| `Obs4_barrido_k_regla_1SE.ipynb` | Barrido de k de 1 a 18 con la regla de una desviación estándar |

## Datos

- `caracteristicas_acusticas.csv`: las 18 características de los 124 audios.
- `folds_5.csv`: pliegues de la validación para las semillas 42, 43 y 44.
- `caracteristicas_ventanas_1.5_0.75_8.csv`: características por ventana (570 ventanas).
- `puntajes_oof_svm.csv`: puntajes fuera de muestra del SVM usados en la opción de rechazo.

## Base de datos original

Los audios no se incluyen porque pertenecen a una base de datos pública (*Audios vowel A PD*, grabaciones de la vocal /a/ sostenida de pacientes con EP y controles). Para repetir el preprocesamiento hay que descargarla de su fuente original y colocarla en las rutas que indican los cuadernos.

## Cómo reproducir

1. Descargar la base de datos y ubicarla en Google Drive, en las rutas de los cuadernos.
2. Ejecutar los cuadernos en el orden de la tabla anterior (preprocesamiento, extracción, clasificación).
3. Los cuadernos de clasificación leen `DATOS/folds_5.csv`; con él se obtienen las mismas 15 particiones del trabajo.
4. Las versiones de las librerías usadas están en el Anexo del documento.

## Aviso

Este es un desarrollo académico para comparar técnicas de procesamiento de señales y aprendizaje automático sobre una base pública. No es un dispositivo de diagnóstico y sus resultados no deben usarse para tomar decisiones clínicas.
