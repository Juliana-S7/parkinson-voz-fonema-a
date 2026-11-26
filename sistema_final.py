"""
SISTEMA FINAL DE DETECCIÓN DE ENFERMEDAD DE PARKINSON (EP) A PARTIR DE LA VOCAL SOSTENIDA /a/
================================================================================================
Entrada : archivo WAV con la vocal /a/ sostenida (cualquier frecuencia de muestreo, mono).
Salida  : puntaje del SVM, probabilidad estimada de EP y dictamen de tres estados:
          "EP", "noEP" o "No concluyente" (más "Audio no válido" si la fonación dura < 1,5 s).

Cadena (idéntica a las Etapas 1 y 2 de la tesis):
  remuestreo 16 kHz -> eliminación de offset DC -> reducción de ruido (prop_decrease 0,3)
  -> eliminación de silencios (top_db 20) -> recorte central de 1,5 s -> normalización por pico
  -> 18 características acústicas (jitter, shimmer, HNR, F0 media y desv., 13 MFCC)
  -> selección de k características (MI + ReliefF, dentro del modelo) -> estandarización -> SVM.

Nota: después de cada paso del preprocesamiento original el audio se guardaba como WAV de 16 bits.
La función _ciclo() reproduce ese redondeo para que las características coincidan con las de la tesis.
"""
import io, os, time, json, tempfile, warnings
import numpy as np
import pandas as pd
import joblib
import librosa
import soundfile as sf
import noisereduce as nr
import parselmouth
from parselmouth.praat import call
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from skrebate import ReliefF

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- parámetros del preprocesamiento
SR_OBJETIVO = 16000
DURACION_FIJA = 1.5
TOP_DB = 20
PROP_DECREASE = 0.3
VENTANA_RUIDO = 0.25
NOMBRES_CARACT = (["jitter_local", "shimmer_local", "hnr", "f0_media", "f0_std"]
                  + [f"mfcc_{i}" for i in range(1, 14)])
COBERTURA_OBJETIVO = 0.70      # fracción de casos con dictamen (el resto es "No concluyente")
SEMILLAS = (42, 43, 44)


class AudioNoValido(Exception):
    """La fonación efectiva dura menos de 1,5 s tras eliminar silencios."""


# ---------------------------------------------------------------- preprocesamiento (Etapa 1)
def _ciclo(y, sr):
    """Guardar y volver a cargar como WAV de 16 bits (así se encadenaban los pasos originales)."""
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV")
    buf.seek(0)
    y2, _ = sf.read(buf, dtype="float32")
    return y2


def _segmento_ruido(y, sr, dur=VENTANA_RUIDO):
    n = int(dur * sr)
    if len(y) <= n:
        return y
    paso = max(1, n // 2)
    mejor_ini, menor_rms = 0, np.inf
    for ini in range(0, len(y) - n + 1, paso):
        rms = np.sqrt(np.mean(y[ini:ini + n] ** 2))
        if rms < menor_rms:
            menor_rms, mejor_ini = rms, ini
    return y[mejor_ini:mejor_ini + n]


def preprocesar(ruta_wav):
    """Devuelve la señal preprocesada (1,5 s a 16 kHz, normalizada por pico) o lanza AudioNoValido."""
    y, sr = librosa.load(ruta_wav, sr=None)
    y = _ciclo(librosa.resample(y, orig_sr=sr, target_sr=SR_OBJETIVO), SR_OBJETIVO)      # 1. remuestreo
    y = _ciclo(y - np.mean(y), SR_OBJETIVO)                                              # 2. offset DC
    perfil = _segmento_ruido(y, SR_OBJETIVO)                                             # 3. ruido
    y = nr.reduce_noise(y=y, sr=SR_OBJETIVO, y_noise=perfil,
                        prop_decrease=PROP_DECREASE, stationary=True)
    y = _ciclo(y, SR_OBJETIVO)
    y, _ = librosa.effects.trim(y, top_db=TOP_DB)                                        # 4. silencios
    y = _ciclo(y, SR_OBJETIVO)
    n = int(DURACION_FIJA * SR_OBJETIVO)                                                 # 5. recorte
    if len(y) < n:
        raise AudioNoValido(f"Fonación efectiva de {len(y) / SR_OBJETIVO:.2f} s (< {DURACION_FIJA} s)")
    ini = (len(y) - n) // 2
    y = _ciclo(y[ini:ini + n], SR_OBJETIVO)
    pico = np.max(np.abs(y))                                                             # 6. pico
    if pico > 0:
        y = y / pico
    return _ciclo(y, SR_OBJETIVO)


# ---------------------------------------------------------------- características (Etapa 2)
def caracteristicas_de_senal(y):
    """Las 18 características de la tesis a partir de la señal ya preprocesada."""
    ruta = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    try:
        sf.write(ruta, y, SR_OBJETIVO)
        snd = parselmouth.Sound(ruta)
        pp = call(snd, "To PointProcess (periodic, cc)", 75, 500)
        fila = {"jitter_local": call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3),
                "shimmer_local": call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)}
        fila["hnr"] = call(call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0), "Get mean", 0, 0)
        pitch = call(snd, "To Pitch", 0.0, 75, 500)
        fila["f0_media"] = call(pitch, "Get mean", 0, 0, "Hertz")
        fila["f0_std"] = call(pitch, "Get standard deviation", 0, 0, "Hertz")
        yy, sr = librosa.load(ruta, sr=None)
        mfcc = librosa.feature.mfcc(y=yy, sr=sr, n_mfcc=13)
        for i in range(13):
            fila[f"mfcc_{i + 1}"] = float(np.mean(mfcc[i]))
    finally:
        os.remove(ruta)
    return fila


def extraer(ruta_wav):
    return caracteristicas_de_senal(preprocesar(ruta_wav))


# ---------------------------------------------------------------- modelo (Etapa 3)
class SelectorConsenso(BaseEstimator, TransformerMixin):
    """Promedia los rankings de Información Mutua y ReliefF y conserva las k mejores (como en la tesis)."""
    def __init__(self, k=7, n_vecinos=10, random_state=42):
        self.k = k; self.n_vecinos = n_vecinos; self.random_state = random_state

    def fit(self, X, y):
        X = np.ascontiguousarray(X, dtype=float); y = np.asarray(y)
        mi = mutual_info_classif(X, y, random_state=self.random_state)
        rel = ReliefF(n_neighbors=self.n_vecinos).fit(X, y).feature_importances_
        prom = (rankdata(-mi, method="average") + rankdata(-rel, method="average")) / 2
        self.indices_ = np.sort(np.lexsort((-mi, -rel, prom))[:self.k])
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.indices_]


def _pipeline():
    return Pipeline([("sc", StandardScaler()), ("sel", SelectorConsenso()), ("clf", SVC(random_state=42))])


GRID = {"sel__k": [5, 7, 10], "clf__C": [0.1, 1, 10, 100],
        "clf__gamma": ["scale", "auto", 0.01, 0.1], "clf__kernel": ["rbf", "linear"]}


def _cargar_datos(ruta_csv, excluir=None):
    df = pd.read_csv(ruta_csv)
    if excluir is not None:
        df = df[df["archivo"] != excluir]
    return df, df[NOMBRES_CARACT].values, (df["etiqueta"] == "EP").astype(int).values


def entrenar(ruta_csv, ruta_folds, ruta_modelo=None, verbose=True):
    """Reentrena con TODOS los registros: busca k e hiperparámetros (CV interna de 3 pliegues, F1),
    y define la zona 'No concluyente' y la calibración con los puntajes fuera de muestra (5 pliegues x 3 semillas)."""
    df, X, y = _cargar_datos(ruta_csv)
    t0 = time.time()
    gs = GridSearchCV(_pipeline(), GRID, cv=StratifiedKFold(3, shuffle=True, random_state=42),
                      scoring="f1", n_jobs=1, refit=True).fit(X, y)
    modelo, params = gs.best_estimator_, gs.best_params_
    t_entren = time.time() - t0
    # puntajes fuera de muestra con la configuración elegida (selección dentro de cada pliegue)
    folds = pd.read_csv(ruta_folds).set_index("archivo").loc[df["archivo"]]
    oof, yy = [], []
    for s in SEMILLAS:
        col = folds[f"fold_s{s}"].values
        for k in sorted(set(col)):
            te = col == k
            m = clone(_pipeline()).set_params(**params).fit(X[~te], y[~te])
            oof.append(m.decision_function(X[te])); yy.append(y[te])
    oof, yy = np.concatenate(oof), np.concatenate(yy)
    delta = float(np.quantile(np.abs(oof), 1 - COBERTURA_OBJETIVO))
    decide = np.abs(oof) >= delta
    calib = LogisticRegression().fit(oof.reshape(-1, 1), yy)
    resumen = {"hiperparametros": {k: (v if not isinstance(v, np.generic) else v.item()) for k, v in params.items()},
               "caracteristicas_seleccionadas": [NOMBRES_CARACT[i] for i in modelo.named_steps["sel"].indices_],
               "delta": delta, "cobertura_oof": float(decide.mean()),
               "exactitud_oof_todos": float(((oof > 0).astype(int) == yy).mean()),
               "exactitud_oof_decididos": float(((oof[decide] > 0).astype(int) == yy[decide]).mean()),
               "segundos_busqueda_y_ajuste": t_entren, "n_registros": int(len(y))}
    paquete = {"modelo": modelo, "calibrador": calib, "delta": delta, "resumen": resumen, "params": params}
    if ruta_modelo:
        joblib.dump(paquete, ruta_modelo)
    if verbose:
        print(json.dumps(resumen, indent=2, ensure_ascii=False))
    return paquete


def entrenar_sin(ruta_csv, archivo, paquete):
    """Modelo con los hiperparámetros del paquete, entrenado SIN un audio (para ejemplos sin fuga de información)."""
    _, X, y = _cargar_datos(ruta_csv, excluir=archivo)
    out = dict(paquete)
    out["modelo"] = clone(_pipeline()).set_params(**paquete["params"]).fit(X, y)
    return out


# ---------------------------------------------------------------- inferencia
def dictamen_de_puntaje(puntaje, paquete):
    if abs(puntaje) < paquete["delta"]:
        return "No concluyente"
    return "EP" if puntaje > 0 else "noEP"


def predecir(ruta_wav, paquete):
    """WAV -> preprocesamiento -> características -> puntaje, probabilidad y dictamen."""
    t0 = time.perf_counter()
    try:
        y = preprocesar(ruta_wav)
    except AudioNoValido as e:
        return {"archivo": os.path.basename(ruta_wav), "dictamen": "Audio no válido", "motivo": str(e)}
    t1 = time.perf_counter()
    fila = caracteristicas_de_senal(y)
    t2 = time.perf_counter()
    x = np.array([[fila[n] for n in NOMBRES_CARACT]])
    puntaje = float(paquete["modelo"].decision_function(x)[0])
    prob = float(paquete["calibrador"].predict_proba([[puntaje]])[0, 1])
    t3 = time.perf_counter()
    return {"archivo": os.path.basename(ruta_wav), "puntaje_svm": round(puntaje, 3),
            "prob_EP": round(prob, 3), "dictamen": dictamen_de_puntaje(puntaje, paquete),
            "seg_preprocesamiento": round(t1 - t0, 3), "seg_caracteristicas": round(t2 - t1, 3),
            "seg_clasificacion": round(t3 - t2, 4), "seg_total": round(t3 - t0, 3)}


def cargar_modelo(ruta_modelo):
    return joblib.load(ruta_modelo)


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "predecir":
        print(json.dumps(predecir(sys.argv[2], cargar_modelo("modelo_final.joblib")), indent=2, ensure_ascii=False))
    else:
        print("Uso: python sistema_final.py predecir audio.wav   (requiere modelo_final.joblib en la carpeta actual)")
