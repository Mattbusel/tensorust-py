from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Type

_PY = {"string": str, "integer": int, "number": float, "boolean": bool, "object": dict}


def _py(s: Dict[str, Any]) -> Any:
    t = s.get("type")
    if t == "array":
        return List[_py(s.get("items", {}))]  # type: ignore[misc]
    return _PY.get(t, Any) if isinstance(t, str) else Any


def model_for(name: str, schema: Dict[str, Any]) -> Type[Any]:
    """A pydantic model for a flat JSON Schema object (the shape every Tensorust tool uses)."""
    from pydantic import Field, create_model

    required = set(schema.get("required", []))
    fields: Dict[str, Tuple[Any, Any]] = {}
    for key, prop in schema.get("properties", {}).items():
        typ = _py(prop)
        desc = prop.get("description")
        if key in required:
            fields[key] = (typ, Field(..., description=desc))
        else:
            fields[key] = (Optional[typ], Field(None, description=desc))
    cls_name = "".join(p.capitalize() for p in name.split("_")) + "Input"
    return create_model(cls_name, **fields)  # type: ignore[call-overload,no-any-return]
