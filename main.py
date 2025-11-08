import cv2
import mediapipe as mp
import time
from enum import Enum
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import websocket
import json
import threading


class Comando(Enum):
    """Comandos disponibles para el robot"""
    IZQUIERDA = "left"
    DERECHA = "right"
    PARAR = "stop"
    AVANZAR = "forward"
    ATRAS = "backward"
    NINGUNO = "ninguno"


@dataclass
class ConfiguracionGestos:
    """Parámetros configurables para la detección de gestos"""
    # Umbrales de detección
    umbral_dedos_extendidos: float = 0.85  # Ratio para considerar dedo extendido
    min_dedos_para_parar: int = 4
    max_dedos_para_avanzar: int = 1  # Puño cerrado para avanzar
    max_dedos_para_lateral: int = 2
    
    # Zonas de la pantalla para movimiento lateral (0-1)
    zona_izquierda_max: float = 0.40
    zona_derecha_min: float = 0.60
    
    # Control de tiempo
    tiempo_cooldown: float = 0.6  # segundos entre cambios de comando
    tiempo_stop_automatico: float = 0.3  # tiempo para enviar stop automático
    
    # Precisión de detección
    confianza_deteccion: float = 0.60
    confianza_seguimiento: float = 0.5
    
    # Optimización de rendimiento
    # ancho_frame: int = 640
    # alto_frame: int = 480
    ancho_frame: int = 320
    alto_frame: int = 240
    modelo_complejidad: int = 0  # 0=Lite, 1=Full

    valocidad: int = 225


class ConexionWebSocket:
    """Maneja la conexión WebSocket con el robot"""
    
    def __init__(self, ip: str, puerto: str):
        self.ip = ip
        self.puerto = puerto
        self.ws = None
        self.conectado = False
        self.lock = threading.Lock()
        
    def conectar(self):
        """Establece la conexión WebSocket"""
        try:
            url = f"ws://{self.ip}:{self.puerto}"
            print(f"Intentando conectar a {url}...")
            
            self.ws = websocket.WebSocket()
            self.ws.connect(url, timeout=5)
            
            self.conectado = True
            print(f"Conectado exitosamente al robot en {self.ip}:{self.puerto}")
            return True
            
        except Exception as e:
            print(f"Error al conectar: {e}")
            self.conectado = False
            return False
    
    def enviar_comando(self, accion: str, velocidad: int = None):
        """Envía un comando al robot en formato JSON"""
        if not self.conectado or self.ws is None:
            return False
        try:
            with self.lock:
                if velocidad != None:
                    comando = {"action": accion, "value": velocidad}
                else:    
                    comando = {"action": accion}
                print(comando)
                mensaje = json.dumps(comando)
                self.ws.send(mensaje)
                print(f"Enviado: {accion}")
                return True
                
        except Exception as e:
            print(f"Error al enviar comando: {e}")
            self.conectado = False
            return False
    
    def desconectar(self):
        """Cierra la conexión WebSocket"""
        if self.ws:
            try:
                self.ws.close()
                print("Desconectado del robot")
            except:
                pass
            self.conectado = False


class DetectorGestos:
    """Clase para detectar gestos de mano usando MediaPipe"""
    
    # Índices de landmarks de MediaPipe
    MUNECA = 0
    PULGAR_CMC = 1
    PULGAR_MCP = 2
    PULGAR_IP = 3
    PULGAR_PUNTA = 4
    
    INDICE_MCP = 5
    INDICE_PIP = 6
    INDICE_DIP = 7
    INDICE_PUNTA = 8
    
    MEDIO_MCP = 9
    MEDIO_PIP = 10
    MEDIO_DIP = 11
    MEDIO_PUNTA = 12
    
    ANULAR_MCP = 13
    ANULAR_PIP = 14
    ANULAR_DIP = 15
    ANULAR_PUNTA = 16
    
    MENIQUE_MCP = 17
    MENIQUE_PIP = 18
    MENIQUE_DIP = 19
    MENIQUE_PUNTA = 20
    
    def __init__(self, config: ConfiguracionGestos):
        self.config = config
        
    def _calcular_distancia(self, punto1, punto2) -> float:
        """Calcula la distancia euclidiana entre dos puntos"""
        return np.sqrt((punto1.x - punto2.x)**2 + 
                      (punto1.y - punto2.y)**2 + 
                      (punto1.z - punto2.z)**2)
    
    def _dedo_extendido(self, landmarks, punta_idx: int, pip_idx: int, mcp_idx: int) -> bool:
        """Determina si un dedo está extendido comparando distancias"""
        punta = landmarks.landmark[punta_idx]
        pip = landmarks.landmark[pip_idx]
        mcp = landmarks.landmark[mcp_idx]
        muneca = landmarks.landmark[self.MUNECA]
        
        dist_punta_muneca = self._calcular_distancia(punta, muneca)
        dist_pip_muneca = self._calcular_distancia(pip, muneca)
        
        ratio = dist_punta_muneca / (dist_pip_muneca + 1e-6)
        
        return ratio > self.config.umbral_dedos_extendidos
    
    def _pulgar_extendido(self, landmarks) -> bool:
        """Detección especial para el pulgar"""
        pulgar_punta = landmarks.landmark[self.PULGAR_PUNTA]
        pulgar_ip = landmarks.landmark[self.PULGAR_IP]
        indice_mcp = landmarks.landmark[self.INDICE_MCP]
        
        dist = self._calcular_distancia(pulgar_punta, indice_mcp)
        
        return dist > 0.1
    
    def _obtener_dedos_extendidos(self, landmarks) -> Tuple[bool, bool, bool, bool, bool]:
        """Retorna el estado de cada dedo"""
        pulgar = self._pulgar_extendido(landmarks)
        indice = self._dedo_extendido(landmarks, self.INDICE_PUNTA, self.INDICE_PIP, self.INDICE_MCP)
        medio = self._dedo_extendido(landmarks, self.MEDIO_PUNTA, self.MEDIO_PIP, self.MEDIO_MCP)
        anular = self._dedo_extendido(landmarks, self.ANULAR_PUNTA, self.ANULAR_PIP, self.ANULAR_MCP)
        menique = self._dedo_extendido(landmarks, self.MENIQUE_PUNTA, self.MENIQUE_PIP, self.MENIQUE_MCP)
        
        return pulgar, indice, medio, anular, menique
    
    def _calcular_vector_direccion(self, landmarks) -> Tuple[float, float, float]:
        """Calcula el vector de dirección de la mano"""
        muneca = landmarks.landmark[self.MUNECA]
        medio_mcp = landmarks.landmark[self.MEDIO_MCP]
        medio_punta = landmarks.landmark[self.MEDIO_PUNTA]
        
        dx = medio_punta.x - medio_mcp.x
        dy = medio_punta.y - medio_mcp.y
        dz = medio_punta.z - medio_mcp.z
        
        magnitud = np.sqrt(dx**2 + dy**2 + dz**2)
        if magnitud > 0:
            dx, dy, dz = dx/magnitud, dy/magnitud, dz/magnitud
        
        return dx, dy, dz
    
    def detectar(self, landmarks) -> Comando:
        """Detecta el gesto basado en los landmarks de la mano"""
        pulgar, indice, medio, anular, menique = self._obtener_dedos_extendidos(landmarks)
        dedos_extendidos = sum([pulgar, indice, medio, anular, menique])
        
        muneca = landmarks.landmark[self.MUNECA]
        medio_punta = landmarks.landmark[self.MEDIO_PUNTA]
        indice_punta = landmarks.landmark[self.INDICE_PUNTA]
        
        dx, dy, dz = self._calcular_vector_direccion(landmarks)
        
        # GESTO: PARAR (PRIORIDAD ALTA) - Mano abierta con dedos arriba
        if dedos_extendidos >= self.config.min_dedos_para_parar:
            if dy < -0.65:  # Dedos apuntando hacia arriba
                return Comando.PARAR
        
        # GESTO: ATRÁS (PRIORIDAD ALTA) - Mano abierta con dedos hacia abajo
        if dedos_extendidos >= self.config.min_dedos_para_parar:
            if dy > 0.65:  # Dedos apuntando hacia abajo
                return Comando.ATRAS
        
        # GESTO: IZQUIERDA / DERECHA - Mano con dedos horizontales
        if dedos_extendidos >= 3:
            apunta_horizontal = abs(dy) < 0.4
            
            if apunta_horizontal:
                if dx < -0.5:
                    return Comando.IZQUIERDA
                elif dx > 0.5:
                    return Comando.DERECHA
        
        # GESTO: AVANZAR - Puño cerrado en el centro
        if dedos_extendidos <= self.config.max_dedos_para_avanzar:
            en_zona_central = self.config.zona_izquierda_max <= muneca.x <= self.config.zona_derecha_min
            
            if en_zona_central:
                return Comando.AVANZAR
        
        return Comando.NINGUNO


class ControladorRobot:
    """Controlador para ejecutar comandos en el robot"""
    
    def __init__(self, config: ConfiguracionGestos, conexion: ConexionWebSocket):
        self.config = config
        self.conexion = conexion
        self.ultimo_comando = Comando.NINGUNO
        self.tiempo_ultimo_comando = 0
        self.tiempo_ultimo_stop = 0
        self.esperando_stop = False
        
    def puede_ejecutar_comando(self, comando: Comando, tiempo_actual: float) -> bool:
        """Determina si se puede ejecutar un nuevo comando según el pulldown"""
        tiempo_transcurrido = tiempo_actual - self.tiempo_ultimo_comando
        return tiempo_transcurrido >= self.config.tiempo_cooldown
    
    def ejecutar(self, comando: Comando, tiempo_actual: float, velocidad: int = None):
        """Ejecuta el comando en el robot vía WebSocket"""
        if comando == Comando.NINGUNO:
            # Si hubo un comando previo y pasó el tiempo, enviar stop automático
            if self.esperando_stop and (tiempo_actual - self.tiempo_ultimo_comando) >= self.config.tiempo_stop_automatico:
                self._enviar_stop()
            return
        
        if not self.puede_ejecutar_comando(comando, tiempo_actual):
            return
        
        # Evitar repetir el mismo comando
        if comando == self.ultimo_comando and comando != Comando.PARAR:
            return
        
        # Mapeo de comandos
        emoji_map = {
            Comando.IZQUIERDA: "👈",
            Comando.DERECHA: "👉",
            Comando.PARAR: "✋",
            Comando.AVANZAR: "⬆️",
            Comando.ATRAS: "⬇️"
        }
        
        # Enviar comando al robot
        if self.conexion.conectado:
            if velocidad != None:
                self.conexion.enviar_comando(comando.value, velocidad)
            else:
                self.conexion.enviar_comando(comando.value)
            print(f"{emoji_map.get(comando, '🤖')} ROBOT: {comando.value.upper()}")
            
            # Si es un comando de movimiento, marcar para enviar stop automático
            if comando in [Comando.AVANZAR, Comando.ATRAS, Comando.IZQUIERDA, Comando.DERECHA]:
                self.esperando_stop = True
            elif comando == Comando.PARAR:
                self.esperando_stop = False
        
        self.ultimo_comando = comando
        self.tiempo_ultimo_comando = tiempo_actual
    
    def _enviar_stop(self):
        """Envía comando de stop automático"""
        if self.conexion.conectado and self.esperando_stop:
            self.conexion.enviar_comando("stop")
            print("STOP automático")
            self.esperando_stop = False
            self.tiempo_ultimo_stop = time.time()


class VisualizadorGestos:
    """Maneja la visualización en pantalla"""
    
    def __init__(self):
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_hands = mp.solutions.hands
        
    def dibujar_landmarks(self, image, landmarks):
        """Dibuja los puntos de la mano"""
        self.mp_drawing.draw_landmarks(
            image,
            landmarks,
            self.mp_hands.HAND_CONNECTIONS,
            self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
            self.mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)
        )
    
    def dibujar_info(self, image, comando: Comando, fps: float, conectado: bool):
        """Dibuja información en pantalla"""
        h, w, _ = image.shape
        
        # Estado de conexión
        estado = "CONECTADO" if conectado else "DESCONECTADO"
        color_estado = (0, 255, 0) if conectado else (0, 0, 255)
        cv2.putText(image, estado, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_estado, 2)
        
        # Comando actual
        if comando != Comando.NINGUNO:
            texto = f"Comando: {comando.value.upper()}"
            cv2.putText(image, texto, (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
        
        # FPS
        cv2.putText(image, f"FPS: {fps:.1f}", (w - 150, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Instrucciones
        cv2.putText(image, "Presiona 'q' para salir", (10, h - 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Zonas de detección lateral
        config = ConfiguracionGestos()
        zona_izq = int(config.zona_izquierda_max * w)
        zona_der = int(config.zona_derecha_min * w)
        cv2.line(image, (zona_izq, 0), (zona_izq, h), (255, 0, 0), 2)
        cv2.line(image, (zona_der, 0), (zona_der, h), (0, 0, 255), 2)


def solicitar_configuracion():
    """Solicita IP y puerto por consola"""
    print("\n" + "=" * 70)
    print("CONFIGURACIÓN DE CONEXIÓN")
    print("=" * 70)
    
    while True:
        ip = input("Ingrese la dirección IP del robot (ej: 192.168.4.1): ").strip()
        if ip:
            break
        print("La IP no puede estar vacía")
    
    while True:
        puerto = input("Ingrese el puerto (ej: 80): ").strip()
        if puerto.isdigit() and 1 <= int(puerto) <= 65535:
            break
        print("Puerto inválido. Debe ser un número entre 1 y 65535")
    
    return ip, puerto


def main():
    """Función principal del sistema de control"""
    
    print("=" * 70)
    print("SISTEMA DE CONTROL DE ROBOT POR GESTOS + WEBSOCKET v3.0")
    print("=" * 70)
    
    # Solicitar configuración
    ip, puerto = solicitar_configuracion()
    
    # Establecer conexión WebSocket
    conexion = ConexionWebSocket(ip, puerto)
    if not conexion.conectar():
        print("No se pudo establecer la conexión. Saliendo...")
        return
    
    # Configuración
    config = ConfiguracionGestos()
    
    # Inicializar componentes
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=config.modelo_complejidad,
        min_detection_confidence=config.confianza_deteccion,
        min_tracking_confidence=config.confianza_seguimiento
    )
    
    detector = DetectorGestos(config)
    controlador = ControladorRobot(config, conexion)
    visualizador = VisualizadorGestos()
    
    # Captura de video
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.ancho_frame)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.alto_frame)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    # Variables para FPS
    tiempo_anterior = time.time()
    fps = 0
    fps_suavizado = 0
    alpha_fps = 0.1
    
    # Mostrar información
    print("\n" + "=" * 70)
    print("GESTOS DISPONIBLES:")
    print("Palma abierta (dedos arriba) → PARAR")
    print("Puño cerrado en el CENTRO → AVANZAR")
    print("Dedos apuntando a la IZQUIERDA → IZQUIERDA")
    print("Dedos apuntando a la DERECHA → DERECHA")
    print("\nNOTA: Después de cada movimiento se envía STOP automáticamente")
    print("\nPresiona 'q' para salir")
    print("=" * 70 + "\n")
    
    try:
        while cap.isOpened():
            success, image = cap.read()
            if not success:
                print("⚠️  Error al capturar imagen")
                break
            
            image = cv2.flip(image, 1)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            
            results = hands.process(image_rgb)
            
            image_rgb.flags.writeable = True
            
            # Calcular FPS
            tiempo_actual = time.time()
            fps = 1 / (tiempo_actual - tiempo_anterior + 1e-6)
            fps_suavizado = alpha_fps * fps + (1 - alpha_fps) * fps_suavizado
            tiempo_anterior = tiempo_actual
            
            comando_detectado = Comando.NINGUNO
            
            # Detectar gestos
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    visualizador.dibujar_landmarks(image, hand_landmarks)
                    
                    comando_actual = detector.detectar(hand_landmarks)
                    
                    if comando_actual != Comando.NINGUNO:
                        comando_detectado = comando_actual
                        controlador.ejecutar(comando_actual, tiempo_actual, config.valocidad)
            else:
                # No se detecta mano, intentar enviar stop si es necesario
                controlador.ejecutar(Comando.NINGUNO, tiempo_actual, config.valocidad)
            
            # Dibujar información
            visualizador.dibujar_info(image, comando_detectado, fps_suavizado, conexion.conectado)
            
            # Mostrar
            cv2.imshow('Control de Robot - Gestos + WebSocket v3.0', image)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    except KeyboardInterrupt:
        print("\nInterrupción del usuario")
    
    finally:
        # Enviar stop final antes de desconectar
        if conexion.conectado:
            conexion.enviar_comando("stop")
        
        conexion.desconectar()
        cap.release()
        cv2.destroyAllWindows()
        print("\nSistema de control detenido")
        print("=" * 70)


if __name__ == "__main__":
    main()