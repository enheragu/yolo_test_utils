import os
import time


class FileLock:
    """Lock por existencia de fichero, ROBUSTO ante procesos muertos.

    - En acquire() escribe su PID en el candado.
    - Si el candado existe pero su PID está muerto (o el contenido no es un PID
      válido, p.ej. candados heredados del formato antiguo ':)'), se considera
      RANCIO y se roba (se borra y se re-adquiere) en vez de esperar para siempre.
    - Un candado de un proceso VIVO se respeta (serialización intacta).
    - release() solo borra el candado si es el nuestro (no pisa el de otro).
    """

    def __init__(self, filename):
        self.filename = filename
        self.acquire()

    def _holder_alive(self):
        """True si el candado lo tiene un proceso VIVO; False si es rancio."""
        try:
            with open(self.filename) as f:
                pid = int(f.read().strip())
        except FileNotFoundError:
            return False          # desapareció -> ya no está bloqueado
        except (ValueError, OSError):
            return False          # contenido inválido (p.ej. ':)' antiguo) -> rancio
        if pid == os.getpid():
            return True           # es nuestro
        try:
            os.kill(pid, 0)       # señal 0 = solo comprobar existencia
            return True           # vivo
        except ProcessLookupError:
            return False          # muerto -> rancio
        except PermissionError:
            return True           # vivo (otro usuario) -> respetar

    def acquire(self):
        while os.path.exists(self.filename):
            if not self._holder_alive():
                # Candado rancio (proceso muerto / contenido inválido) -> robarlo
                try:
                    os.remove(self.filename)
                except FileNotFoundError:
                    pass
                break
            time.sleep(0.5)
        with open(self.filename, "w") as file:
            file.write(str(os.getpid()))
            file.flush()
            os.fsync(file.fileno())

    def __enter__(self):
        # Needed to work with 'with' context
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        # Needed to work with 'with' context
        self.release()

    def release(self):
        # Solo borra si el candado es NUESTRO (no pisa el de otro proceso vivo).
        try:
            with open(self.filename) as f:
                pid = int(f.read().strip())
            if pid != os.getpid():
                return
        except FileNotFoundError:
            return
        except (ValueError, OSError):
            pass  # contenido inválido -> limpiar igualmente
        try:
            os.remove(self.filename)
        except FileNotFoundError:
            pass

    def __del__(self):
        # __del__ puede ejecutarse durante el apagado del intérprete, cuando los
        # builtins (open) ya no existen -> nunca debe lanzar.
        try:
            self.release()
        except Exception:
            pass
