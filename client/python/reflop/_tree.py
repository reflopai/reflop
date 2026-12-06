# SPDX-License-Identifier: Apache-2.0
"""Pytree walks for the dispatch hot path (GH#109).

Every op on a reflop tensor walks its arguments and its outputs several
times. torch.utils._pytree does that in general Python, which cost about a
third of an eager step's client time. The functions here give exactly the
same results as tree_flatten(x)[0] and tree_map: they walk plain tuples,
lists and dicts themselves, in pytree's order, and hand any other pytree
node (torch.Size, namedtuples, OrderedDict, registered types) to pytree.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from torch.utils import _pytree as _pt

# pytree's own registry (a live dict: types registered later are seen too).
_NODES = _pt.SUPPORTED_NODES
_PLAIN = (tuple, list, dict)


def _other_node(x) -> bool:
    """x is a pytree node that is not a plain tuple, list or dict. Every
    namedtuple and structseq is a tuple, so isinstance covers the node
    types pytree recognizes without registering them."""
    return type(x) in _NODES or isinstance(x, _PLAIN)


def leaves(tree: Any) -> list:
    """tree_flatten(tree)[0]."""
    out: list = []
    _into(tree, out)
    return out


def _into(x, out: list) -> None:
    t = type(x)
    if t is tuple or t is list:
        items = x
    elif t is dict:
        items = x.values()
    elif _other_node(x):
        out.extend(_pt.tree_flatten(x)[0])
        return
    else:
        out.append(x)
        return
    for y in items:
        ty = type(y)
        if ty is tuple or ty is list or ty is dict or _other_node(y):
            _into(y, out)
        else:
            out.append(y)


def tree_map(fn: Callable[[Any], Any], tree: Any) -> Any:
    """pytree's tree_map(fn, tree): fn on every leaf, in leaves() order."""
    t = type(tree)
    if t is tuple:
        return tuple([tree_map(fn, y) for y in tree])
    if t is list:
        return [tree_map(fn, y) for y in tree]
    if t is dict:
        return {k: tree_map(fn, v) for k, v in tree.items()}
    if _other_node(tree):
        return _pt.tree_map(fn, tree)
    return fn(tree)
