import os
from typing import Optional, Tuple

ALLOWED_TEXT_EXTENSIONS = ('.txt', '.md', '.json', '.py', '.js', '.jsx', '.ts', '.tsx')

def resolve_safe_path(requested_path: str, allowed_root: str) -> Tuple[Optional[str], Optional[str]]:
    """Resolve a path and check that it stays inside allowed_root.

    Returns:
        (safe_path, None) if it is valid, or (None, error_message) if not.
    """
    root = os.path.realpath(allowed_root)

    if not os.path.isdir(root):
        return None, f"El directorio permitido '{allowed_root}' no existe o no es una carpeta."

    # Relative paths are taken relative to the sandbox; absolute ones are validated too.
    if os.path.isabs(requested_path):
        candidate = requested_path
    else:
        candidate = os.path.join(root, requested_path)

    resolved = os.path.realpath(candidate)

    try:
        common = os.path.commonpath([root, resolved])
    except ValueError:
        # On Windows, paths on different drives have no common path.
        return None, "Acceso denegado: la ruta solicitada está fuera del directorio permitido."

    if common != root:
        return None, "Acceso denegado: la ruta solicitada está fuera del directorio permitido."

    return resolved, None


def is_allowed_text_file(filename: str) -> bool:
    """True if the name ends in an allowed text extension."""
    return filename.lower().endswith(ALLOWED_TEXT_EXTENSIONS)
