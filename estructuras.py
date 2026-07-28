# mensajes = ["hola", "como estas", "bueno", "este"]

# for m in mensajes: 
    # print(m)
from dataclasses import dataclass, field
from typing import List, Optional

@dataclass(slots=True, frozen=False)
class Item:
    """Representa un producto individual dentro del inventario."""
    nombre: str
    precio: float
    etiquetas: List[str] = field(default_factory=list)

@dataclass(slots=True)
class Inventario:
    """Estructura principal para gestionar una lista de items."""
    almacen: str
    items: List[Item] = field(default_factory=list)
    capacidad_maxima: Optional[int] = None

    def agregar_item(self, item: Item) -> None:
        """Agrega un item si no supera la capacidad máxima."""
        if self.capacidad_maxima and len(self.items) >= self.capacidad_maxima:
            raise ValueError("El inventario está lleno.")
        self.items.append(item)

# Uso de la estructura
if __name__ == "__main__":
    producto = Item(nombre="Teclado", precio=45.50, etiquetas=["periféricos", "usb"])
    mi_inventario = Inventario(almacen="Central", capacidad_maxima=10)
    
    mi_inventario.agregar_item(producto)
    print(mi_inventario)
