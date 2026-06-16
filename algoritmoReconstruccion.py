import numpy as np
from scipy.ndimage import gaussian_filter1d
from skimage.restoration import unwrap_phase as _sk_unwrap

L_MONTAJE = 285.0
B_MONTAJE = 89.0
P0_REFERENCIA = 2.52
theta = np.arctan(B_MONTAJE / L_MONTAJE)
P_0 = P0_REFERENCIA
PANTALLA_ALTO_CM = 55.4
PANTALLA_ANCHO_CM = 84.0
EJE_FASE = 0

def float_arr(arr):
    return np.asarray(arr, dtype=np.float64)

def intensidad_lineal(frame, linealizar_srgb=False):
    frame_original = np.asarray(frame)
    frame = float_arr(frame_original)

    if np.issubdtype(frame_original.dtype, np.integer):
        frame = frame / np.iinfo(frame_original.dtype).max
    elif frame.size and np.nanmax(frame) > 1.0:
        maximo = np.nanmax(frame)
        frame = frame / (255.0 if maximo <= 255.0 else maximo)

    frame = np.clip(frame, 0.0, 1.0)
    if not linealizar_srgb:
        return frame

    return np.where(frame <= 0.04045,frame / 12.92,((frame + 0.055) / 1.055) ** 2.4,)

def imagen_gris(frame, linealizar_srgb=False):
    frame = np.asarray(frame)
    if frame.ndim == 2:
        return intensidad_lineal(frame, linealizar_srgb=linealizar_srgb)
    if frame.ndim == 3 and frame.shape[-1] in (3, 4):
        rgb = intensidad_lineal(frame[..., :3], linealizar_srgb=linealizar_srgb)
        return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    raise ValueError(
        "Cada imagen debe ser 2D, RGB o RGBA; "
        f"se recibio una imagen con forma {frame.shape}."
    )

def stack_fase(
    frames,
    linealizar_srgb=False,
):
    if len(frames) != 4:
        raise ValueError(
            "Se necesitan exactamente cuatro imagenes para calcular la fase."
        )
    frames_gris = [
        imagen_gris(frame, linealizar_srgb=linealizar_srgb)
        for frame in frames
    ]
    if len({frame.shape for frame in frames_gris}) != 1:
        raise ValueError("Las cuatro imagenes deben tener la misma forma.")
    stack = np.stack(frames_gris, axis=0)
    if stack.ndim != 3:
        raise ValueError(
            "Se necesitan cuatro imagenes/arreglos con forma (4, alto, ancho)."
        )
    return stack

def normalizar_intensidad_comun(stacks, mean_objetivo=None, std_objetivo=None, eps=1e-8):
    stacks = [float_arr(s) for s in stacks]
    frames = [frame for stack in stacks for frame in stack]

    medias = np.array([np.nanmean(frame) for frame in frames])
    desviaciones = np.array([np.nanstd(frame) for frame in frames])

    if mean_objetivo is None:
        mean_objetivo = float(np.nanmean(medias))
    if std_objetivo is None:
        std_objetivo = float(np.nanmean(desviaciones))

    normalizados = []
    for stack in stacks:
        stack_norm = np.stack(
            [
                (frame - np.nanmean(frame)) / (np.nanstd(frame) + eps)
                * std_objetivo
                + mean_objetivo
                for frame in stack
            ],
            axis=0,
        )
        normalizados.append(stack_norm)

    return normalizados

def cuatro_envuelto(I1, I2, I3, I4):
    I1 = float_arr(I1)
    I2 = float_arr(I2)
    I3 = float_arr(I3)
    I4 = float_arr(I4)
    if not (I1.shape == I2.shape == I3.shape == I4.shape):
        raise ValueError("Las cuatro entradas deben tener la misma forma.")
    return np.arctan2(I4 - I2, I1 - I3)

def envolver_phi(phi):
    return np.arctan2(np.sin(phi), np.cos(phi))

def desenvolver(phi_wrapped):
    phi_wrapped = float_arr(phi_wrapped)
    return np.asarray(_sk_unwrap(phi_wrapped), dtype=np.float64)

def angulo_proyector(L=L_MONTAJE, B=B_MONTAJE):
    L = float(L)
    B = float(B)
    if not (np.isfinite(L) and np.isfinite(B)) or L <= 0 or B <= 0:
        raise ValueError("L y B deben ser longitudes positivas en cm.")
    return np.arctan(B / L)

def fase_altura_lineal(delta_phi, L=L_MONTAJE, B=B_MONTAJE, p0=P0_REFERENCIA):
    delta_phi = float_arr(delta_phi)
    theta_local = angulo_proyector(L=L, B=B)
    return (delta_phi / (2.0 * np.pi)) * (float(p0) / np.tan(theta_local))

def fase_altura_triangulacion(delta_phi, L=L_MONTAJE, B=B_MONTAJE, p0=P0_REFERENCIA):
    delta_phi = float_arr(delta_phi)
    CD = (p0 / (2.0 * np.pi)) * delta_phi
    return (L * CD) / (B + CD)

def fase_altura(delta_phi, L=L_MONTAJE, B=B_MONTAJE, p0=P0_REFERENCIA):
    return fase_altura_lineal(delta_phi=delta_phi, L=L, B=B, p0=p0)

def periodo_franja_px(phi, eje=EJE_FASE):
    phi = float_arr(phi)
    dphi = np.diff(phi, axis=eje)
    dphi = np.arctan2(np.sin(dphi), np.cos(dphi))
    grad = np.nanmedian(np.abs(dphi))
    if not np.isfinite(grad) or grad <= 0:
        return np.nan
    return 2.0 * np.pi / grad

def _longitud_positiva_cm(valor, nombre):
    valor = float(valor)
    if not np.isfinite(valor) or valor <= 0:
        raise ValueError(f"{nombre} debe ser una longitud positiva en cm.")
    return valor

def escala_lateral_cm_px(phi_ref, p0=P0_REFERENCIA, eje=EJE_FASE):
    T_px = periodo_franja_px(phi_ref, eje=eje)
    if not np.isfinite(T_px) or T_px <= 0:
        return np.nan
    return p0 / T_px

def escalas_malla_cm_px(
    forma,
    ancho_cm=PANTALLA_ANCHO_CM,
    alto_cm=PANTALLA_ALTO_CM,
):
    alto_cm = _longitud_positiva_cm(alto_cm, "alto_cm")
    ancho_cm = _longitud_positiva_cm(ancho_cm, "ancho_cm")
    ny, nx = forma[:2]
    escala_x = ancho_cm / (nx - 1) if nx > 1 else np.nan
    escala_y = alto_cm / (ny - 1) if ny > 1 else np.nan
    return escala_x, escala_y

def malla_fisica(
    forma,
    ancho_cm=PANTALLA_ANCHO_CM,
    alto_cm=PANTALLA_ALTO_CM,
):
    escala_x, escala_y = escalas_malla_cm_px(
        forma,
        ancho_cm=ancho_cm,
        alto_cm=alto_cm,
    )
    ny, nx = forma[:2]
    x_cm = np.arange(nx, dtype=np.float64) * (0.0 if nx <= 1 else escala_x)
    y_cm = np.arange(ny, dtype=np.float64) * (0.0 if ny <= 1 else escala_y)
    return x_cm, y_cm

def mascara_circular_posiciones(forma, x=None, y=None, centro=None, radio=None):
    ny, nx = tuple(forma[:2])
    x = np.arange(nx, dtype=np.float64) if x is None else float_arr(x).ravel()
    y = np.arange(ny, dtype=np.float64) if y is None else float_arr(y).ravel()
    if x.size != nx or y.size != ny:
        raise ValueError(
            f"Tamano de coordenadas incoherente: forma={(ny, nx)}, x={x.size}, y={y.size}."
        )
    if radio is None:
        raise ValueError("Debe indicarse radio para seleccionar el objeto circular.")

    radio = float(radio)
    if not np.isfinite(radio) or radio <= 0:
        raise ValueError("radio debe ser un numero positivo.")

    if centro is None:
        centro = ((float(x[0]) + float(x[-1])) / 2.0, (float(y[0]) + float(y[-1])) / 2.0)
    cx, cy = map(float, centro)
    if not (np.isfinite(cx) and np.isfinite(cy)):
        raise ValueError("centro debe contener coordenadas finitas (x, y).")

    xx, yy = np.meshgrid(x, y)
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= radio ** 2

def recortar_por_circulo(mapa, x=None, y=None, centro=None, radio=None, valor_fuera=np.nan):
    mapa = float_arr(mapa)
    if mapa.ndim != 2:
        raise ValueError(f"mapa debe ser 2D; se recibio forma {mapa.shape}.")
    mascara = mascara_circular_posiciones(
        mapa.shape,
        x=x,
        y=y,
        centro=centro,
        radio=radio,
    )
    return np.where(mascara, mapa, valor_fuera)

def main_flujo(
    fotos,
    fotos_referencia,
    L=L_MONTAJE,
    B=B_MONTAJE,
    p0=P0_REFERENCIA,
    periodo_franja_cm=None,
    ancho_pantalla_cm=PANTALLA_ANCHO_CM,
    alto_pantalla_cm=PANTALLA_ALTO_CM,
    eje_fase=EJE_FASE,
    linealizar_srgb=False,
    normalizar_intensidad=False,
    intensidad_mean_objetivo=None,
    intensidad_std_objetivo=None,
):
    periodo_franja_cm = p0 if periodo_franja_cm is None else periodo_franja_cm
    periodo_franja_cm = _longitud_positiva_cm(
        periodo_franja_cm,
        "periodo_franja_cm",
    )

    object_fotos = stack_fase(
        fotos,
        linealizar_srgb=linealizar_srgb,
    )

    ref_fotos = stack_fase(
        fotos_referencia,
        linealizar_srgb=linealizar_srgb,
    )
    if normalizar_intensidad:
        object_fotos, ref_fotos = normalizar_intensidad_comun(
            [object_fotos, ref_fotos],
            mean_objetivo=intensidad_mean_objetivo,
            std_objetivo=intensidad_std_objetivo,
        )
    phi_obj_envuelto = cuatro_envuelto(*object_fotos)
    phi_ref_envuelto = cuatro_envuelto(*ref_fotos)
    delta_phi_envuelto = envolver_phi(phi_obj_envuelto - phi_ref_envuelto)
    delta_phi_ref = desenvolver(delta_phi_envuelto)

    h0 = fase_altura(delta_phi=delta_phi_ref, L=L, B=B, p0=periodo_franja_cm)

    periodo_px = periodo_franja_px(phi_ref_envuelto, eje=eje_fase)
    escala_periodo = escala_lateral_cm_px(
        phi_ref_envuelto,
        p0=periodo_franja_cm,
        eje=eje_fase,
    )
    escala_x, escala_y = escalas_malla_cm_px(
        h0.shape,
        ancho_cm=ancho_pantalla_cm,
        alto_cm=alto_pantalla_cm,
    )
    escala_lateral = escala_y if eje_fase == 0 else escala_x
    x_cm, y_cm = malla_fisica(
        h0.shape,
        ancho_cm=ancho_pantalla_cm,
        alto_cm=alto_pantalla_cm,
    )

    return {
        "h0": h0,
        "delta_phi": delta_phi_ref,
        "periodo_px": periodo_px,
        "periodo_franja_cm": periodo_franja_cm,
        "modelo_altura": "lineal_pdf",
        "theta_rad": angulo_proyector(L=L, B=B),
        "theta_deg": np.degrees(angulo_proyector(L=L, B=B)),
        "L_montaje_cm": float(L),
        "B_montaje_cm": float(B),
        "ancho_pantalla_cm": float(ancho_pantalla_cm),
        "alto_pantalla_cm": float(alto_pantalla_cm),
        "escala_x_cm_px": escala_x,
        "escala_y_cm_px": escala_y,
        "escala_lateral_cm_px": escala_lateral,
        "escala_periodo_cm_px": escala_periodo,
        "x_cm": x_cm,
        "y_cm": y_cm,
    }
