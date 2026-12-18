"""Category-name normalisation: English names, Spanish / English aliases, plurals and fuzzy matches
-> ``category_id``. Never invents an id: returns ``None`` when unsure."""

from __future__ import annotations

from rapidfuzz import fuzz, process

# Static alias table (English and Rioplatense Spanish). Global knowledge, not tied to any image.
_CATEGORY_ALIASES = {
    "door handle": "doorknob", "pomo de puerta": "doorknob", "pomo": "doorknob", "perilla": "knob",
    "outlet": "wall socket", "socket": "wall socket", "power outlet": "wall socket", "electrical outlet": "wall socket", "tomacorriente": "wall socket", "enchufe": "wall socket",
    "jar": "vase", "flower vase": "vase", "jarron": "vase", "jarrón": "vase", "florero": "vase",
    "pants": "trousers", "pant": "trousers", "pantalones": "trousers", "pantalon": "trousers", "pantalón": "trousers",
    "wristwatch": "watch", "reloj de pulsera": "watch", "reloj": "clock",
    "bag": "handbag", "purse": "handbag", "bolso": "handbag", "cartera": "handbag",
    "bolsa de plastico": "plastic bag", "bolsa de plástico": "plastic bag",
    "cap": "baseball cap", "gorra de beisbol": "baseball cap", "gorra de béisbol": "baseball cap", "gorra": "baseball cap",
    "batting glove": "baseball glove", "mitt": "baseball glove", "guante de beisbol": "baseball glove", "guante de béisbol": "baseball glove",
    "keyboard": "computer keyboard", "teclado de computadora": "computer keyboard", "teclado": "computer keyboard",
    "pottery": "flowerpot", "plant pot": "flowerpot", "flower pot": "flowerpot", "maceta": "flowerpot", "macetero": "flowerpot",
    "mango": "handle", "manija": "handle",
    "computer portable": "laptop", "notebook": "laptop", "laptop computer": "laptop", "computadora portatil": "laptop", "computadora portátil": "laptop",
    "jeans": "jean", "vaquero": "jean",
    "mouse": "computer mouse", "mouse de computadora": "computer mouse", "raton": "computer mouse", "ratón": "computer mouse",
    "cellphone": "cell phone", "cellular telephone": "cell phone", "mobile phone": "cell phone", "phone": "cell phone", "telefono celular": "cell phone", "teléfono celular": "cell phone", "celular": "cell phone",
    "poster": "signboard", "sign": "signboard", "cartel": "signboard", "letrero": "signboard",
    "bank": "bench", "park bench": "bench", "banco": "bench",
    "television": "television set", "tv": "television set", "tv set": "television set", "televisor": "television set",
    "collar": "necklace", "chain": "necklace",
    "leash": "strap", "correa": "strap",
    "table of surf": "surfboard", "table of surfing": "surfboard", "surf board": "surfboard", "tabla de surf": "surfboard",
    "tent": "awning", "canopy": "awning", "toldo": "awning",
    "glasses": "spectacles", "eyeglasses": "spectacles", "gafas": "spectacles", "anteojos": "spectacles", "lentes": "spectacles",
    "sunglass": "sunglasses", "gafas de sol": "sunglasses", "anteojos de sol": "sunglasses",
    "cuenco": "bowl", "tazon": "bowl", "tazón": "bowl", "bol": "bowl",
    "table cloth": "tablecloth", "mantel": "tablecloth",
    "pancarta": "banner", "servilleta": "napkin", "cuchillo": "knife", "tenedor": "fork",
    "socks": "sock", "calcetin": "sock", "calcetín": "sock", "media": "sock",
    "raqueta de tenis": "tennis racket", "cinturon": "belt", "cinturón": "belt",
    "sofa": "sofa", "sofá": "sofa", "sillon": "sofa", "sillón": "sofa",
    "plato": "plate", "zapato": "shoe", "camisa": "shirt", "patineta": "skateboard",
    "guante": "glove", "almohada": "pillow", "mochila": "backpack", "botella": "bottle",
    "cama": "bed", "perro": "dog", "vaca": "cow", "refrigerador": "refrigerator", "heladera": "refrigerator",
    "caja": "box", "elefante": "elephant", "anillo": "ring",
}

class CategoryNormalizer:
    """``normalizer(name) -> category_id | None``.

    Replaces the notebook's ``normalize_category`` and its globals (``VOCAB``, ``CONFIG``).
    """

    def __init__(self, vocab: dict[int, str], fuzzy_threshold: float):
        self.vocab = vocab
        self.fuzzy_threshold = fuzzy_threshold
        self._vocab_name_to_id_lower = {name.lower(): cid for cid, name in vocab.items()}

    def __call__(self, name: str) -> int | None:
        """Category name (text: English or a common alias, possibly plural or slightly misspelled)
        -> category_id, or ``None`` if it cannot be resolved with confidence."""
        if not name:
            return None
        lookup = self._vocab_name_to_id_lower
        key = name.strip().lower().replace("_", " ")
        if key in lookup:
            return lookup[key]
        if key in _CATEGORY_ALIASES:
            target = _CATEGORY_ALIASES[key]
            if target in lookup:
                return lookup[target]
        if key.endswith("es") and key[:-2] in lookup:
            return lookup[key[:-2]]
        if key.endswith("s") and key[:-1] in lookup:
            return lookup[key[:-1]]
        match = process.extractOne(key, lookup.keys(), scorer=fuzz.ratio)
        if match is not None and match[1] >= self.fuzzy_threshold:
            return lookup[match[0]]
        return None
