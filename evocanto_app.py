# evocanto_app.py
"""
Evocanto - Prototipo base (Streamlit)
Funcionalidad:
- Subir archivo de audio (.wav, .mp3)
- Mostrar reproductor
- Calcular y mostrar espectrograma (STFT)
- Mostrar FFT / espectro de magnitud
- Estimar formantes usando LPC (método básico)
- Panel simple con métricas: duración, sample rate, RMS
- Listo para extender con análisis pedagógico / IA

Ejecutar:
    streamlit run evocanto_app.py
"""

import streamlit as st
import numpy as np
import io
import os
from tempfile import NamedTemporaryFile

# Try to import preferred audio libraries; fallback if needed
try:
    import librosa
    import librosa.display
    HAS_LIBROSA = True
except Exception:
    HAS_LIBROSA = False

try:
    import soundfile as sf
    HAS_SOUNDFILE = True
except Exception:
    HAS_SOUNDFILE = False

from scipy import signal
from scipy.fft import rfft, rfftfreq

import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_title="Evocanto — Prototipo", layout="wide", initial_sidebar_state="expanded")
st.title("Evocanto — Entorno académico experimental")
st.markdown(
"Versión experimental del motor de análisis acústico de **Evocanto 2.0**, "
"desarrollada con fines **académicos y de investigación**. "
"Permite analizar muestras de voz cantada y obtener estimaciones de parámetros acústicos básicos."
)


# Sidebar
st.sidebar.header("Parámetros de análisis (uso académico)")
n_fft = st.sidebar.selectbox("Tamaño FFT (n_fft)", [512, 1024, 2048, 4096], index=2)
hop_length = st.sidebar.selectbox("Hop length", [64, 128, 256, 512], index=2)
max_formants = st.sidebar.slider("Número de formantes a mostrar", 1, 5, 3)

uploaded_file = st.file_uploader("Sube un archivo de audio (wav, mp3)", type=["wav", "mp3", "m4a", "flac"])

def load_audio(file_obj, sr=None):
    """
    Intenta cargar usando librosa (si disponible), si no, intenta soundfile.
    Devuelve: y (np.ndarray mono), sr (int)
    """
    data = file_obj.read()
    # Make a local temporary file because some loaders need a filename
    with NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        try:
            tmp.write(data)
            tmp.flush()
            tmp_fn = tmp.name
        finally:
            tmp.close()

    y = None
    sample_rate = None

    if HAS_LIBROSA:
        try:
            y, sample_rate = librosa.load(tmp_fn, sr=sr, mono=True)
        except Exception as e:
            st.warning(f"librosa.load falló: {e}")
            y = None

    if y is None and HAS_SOUNDFILE:
        try:
            y_full, sample_rate = sf.read(tmp_fn, always_2d=False)
            # Convert to mono if stereo
            if y_full.ndim > 1:
                y = np.mean(y_full, axis=1)
            else:
                y = y_full
            # librosa uses float32 in [-1,1], convert if necessary
            if y.dtype != np.float32 and y.dtype != np.float64:
                # normalize
                maxv = np.abs(y).max()
                if maxv > 0:
                    y = y.astype(np.float32) / maxv
                else:
                    y = y.astype(np.float32)
        except Exception as e:
            st.error(f"Error al leer audio con soundfile: {e}")
            y = None

    # Last fallback: try scipy (wavread) - scipy.io.wavfile
    if y is None:
        try:
            from scipy.io import wavfile
            sr_w, y_w = wavfile.read(tmp_fn)
            sample_rate = sr_w
            if y_w.ndim > 1:
                y = np.mean(y_w, axis=1)
            else:
                y = y_w
            # normalize to [-1,1]
            if y.dtype != np.float32 and y.dtype != np.float64:
                maxv = np.abs(y).max()
                if maxv > 0:
                    y = y.astype(np.float32) / maxv
                else:
                    y = y.astype(np.float32)
        except Exception as e:
            st.error(f"No fue posible cargar el audio: {e}")
            y = None

    # cleanup
    try:
        os.unlink(tmp_fn)
    except Exception:
        pass

    return y, sample_rate

def plot_spectrogram(y, sr, n_fft=2048, hop_length=256):
    if HAS_LIBROSA:
        S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
        S_db = librosa.amplitude_to_db(S, ref=np.max)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
        times = librosa.frames_to_time(np.arange(S_db.shape[1]), sr=sr, hop_length=hop_length, n_fft=n_fft)
    else:
        # fallback: scipy spectrogram
        freqs, times, Sxx = signal.spectrogram(y, fs=sr, nperseg=n_fft, noverlap=n_fft - hop_length)
        S_db = 10 * np.log10(Sxx + 1e-10)

    fig = go.Figure(data=go.Heatmap(
        z=S_db,
        x=times,
        y=freqs,
        colorscale='Viridis'
    ))
    fig.update_layout(
        title="Espectrograma (dB)",
        xaxis_title="Tiempo (s)",
        yaxis_title="Frecuencia (Hz)",
        height=450
    )
    return fig

def plot_fft(y, sr):
    N = len(y)
    yf = np.abs(rfft(y))
    xf = rfftfreq(N, 1/sr)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xf, y=yf, mode='lines'))
    fig.update_layout(title="Espectro de magnitud (FFT)",
                      xaxis_title="Frecuencia (Hz)",
                      yaxis_title="Magnitud",
                      height=350)
    return fig

def rms_db(y):
    rms = np.sqrt(np.mean(y**2))
    # dBFS approx
    if rms > 0:
        return 20 * np.log10(rms)
    else:
        return -np.inf

def lpc_formants(y, sr, order=12, n_formants=3):
    """
    Estimación básica de formantes usando LPC (autocorrelation method).
    Devuelve lista de (frequency_hz, bandwidth_hz).
    Nota: este es un estimador simple para prototipo. Para uso avanzado, usar herramientas especializadas.
    """
    # Pre-emphasis
    y = signal.lfilter([1, -0.97], [1], y)

    # Windowing: analyze a central segment (steady-state)
    N = len(y)
    if N < 1024:
        frame = y
    else:
        start = N//2 - 512
        frame = y[start:start+1024]

    # Autocorrelation
    # Levinson-Durbin via librosa or numpy
    try:
        if HAS_LIBROSA:
            a = librosa.lpc(frame, order=order)
        else:
            # basic autocorrelation method -> solve Toeplitz
            r = np.correlate(frame, frame, mode='full')
            mid = len(r)//2
            R = r[mid:mid+order+1]
            # Build Toeplitz
            from scipy.linalg import toeplitz
            toe = toeplitz(R[:-1])
            rhs = -R[1:]
            a = np.concatenate(([1.0], np.linalg.solve(toe, rhs)))
    except Exception as e:
        st.warning(f"No fue posible calcular LPC con método preferido: {e}")
        return []

    # Find roots
    roots = np.roots(a)
    roots = [r for r in roots if np.imag(r) >= 0.01]  # positive imaginary part
    angz = np.angle(roots)
    frqs = angz * (sr / (2*np.pi))
    bw = -0.5 * (sr / (2*np.pi)) * np.log(np.abs(roots))
    # Filter reasonable frequencies
    formants = []
    for f, b in zip(frqs, bw):
        if 90 < f < 8000 and b < 400:  # heuristics
            formants.append((f, b))
    # sort by frequency
    formants = sorted(formants, key=lambda x: x[0])
    # limit
    return formants[:n_formants]

if uploaded_file is not None:
    st.info("Cargando audio...")
    y, sr = load_audio(uploaded_file, sr=None)

    if y is None or sr is None:
        st.error("No se pudo leer el archivo de audio. Asegúrate de subir un .wav o .mp3 válido.")
    else:
        # --- DETECCIÓN DE F0 Y ESTABILIDAD ---
        try:
            if HAS_LIBROSA:
                f0, voiced_flag, voiced_probs = librosa.pyin(
                    y,
                    fmin=librosa.note_to_hz('C2'),
                    fmax=librosa.note_to_hz('C6')
                )
            else:
                raise Exception("Librosa no disponible")  
            
            f0_mean = np.nanmean(f0)
            f0_std = np.nanstd(f0)

            if f0_mean > 300:
                modo = "agudo"
            elif f0_mean > 200:
                modo = "medio"
            else:
                modo = "grave"

            estable = f0_std < 10

        except Exception:
            f0_mean = None
            modo = "desconocido"
            estable = False

        duration = len(y) / sr
        st.sidebar.markdown(f"**Duración:** {duration:.2f} s")
        st.sidebar.markdown(f"**Sample rate:** {sr} Hz")
        st.sidebar.markdown(f"**Muestras:** {len(y)}")
        st.sidebar.markdown(f"**RMS (dB):** {rms_db(y):.1f} dB")

        st.audio(uploaded_file)

        col1, col2 = st.columns([2,1])

        with col1:
            st.subheader("Espectrograma")
            spec_fig = plot_spectrogram(y, sr, n_fft=n_fft, hop_length=hop_length)
            st.plotly_chart(spec_fig, use_container_width=True)

            st.subheader("FFT (espectro de magnitud)")
            fft_fig = plot_fft(y, sr)
            st.plotly_chart(fft_fig, use_container_width=True)

        with col2:
            st.subheader("Formantes (estimación acústica – método LPC)")
            st.caption(
                "Las formantes se estiman mediante un método LPC básico. "
                "Los valores obtenidos deben interpretarse dentro de un marco académico."
            )

            lpc_order = int(2 + sr/1000)
            lpc_order = max(8, min(24, lpc_order))
            formants = lpc_formants(y, sr, order=lpc_order, n_formants=max_formants)

            # --- MENSAJES INTELIGENTES ---
            if len(formants) == 0:
                if modo == "agudo":
                    st.warning("En registros agudos, la estimación de formantes puede ser menos precisa. Intenta una vocal sostenida.")
                else:
                    st.warning("No se pudieron detectar formantes. Intenta una vocal sostenida.")
            else:
                fm_table = []
                for i, (f, b) in enumerate(formants, start=1):
                    fm_table.append({
                        "Formante": f"F{i}",
                        "Frecuencia (Hz)": f"{f:.0f}",
                        "Ancho banda (Hz)": f"{b:.0f}"
                    })
                st.table(fm_table)

            # --- NUEVO BLOQUE DE INFORMACIÓN ---
            st.subheader("Análisis vocal")

            if f0_mean is not None:
                st.write(f"Frecuencia fundamental promedio: **{f0_mean:.1f} Hz**")
                st.write(f"Registro detectado: **{modo}**")
            else:
                st.write("No se pudo estimar la frecuencia fundamental.")

            if not estable:
                st.warning("La señal no es estable. Intenta una vocal sostenida para un mejor análisis.")

            st.markdown("---")
            st.markdown("**Notas metodológicas:**")
            st.write("- Usa vocales sostenidas para mejores resultados.")
            st.write("- En registros agudos, los armónicos se separan más.")

else:
    st.info("Sube un archivo para comenzar. Recomendado: .wav a 44.1 kHz o .mp3")
    st.markdown("""
    **Sugerencias:**
    - Para mejores resultados con formantes, sube notas sostenidas (vocales) de 0.5s o más.
    - Este prototipo estima formantes con LPC básico; versiones futuras mejorarán la robustez.
    """)
    st.markdown("---")
    st.caption(
        "Acceso académico controlado · "
        "Este entorno corresponde a una implementación experimental del análisis acústico "
        "asociado al proyecto Evocanto 2.0. "
        "No constituye el software Evocanto en su versión pedagógica o comercial completa. "
        "Uso exclusivo para fines académicos y de investigación."
)
