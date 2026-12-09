"""Global gradient-norm measurement and clipping for the scalar micrograd engine.

The entry point is PyTorch-like::

    from micrograd.clip import clip_grad_norm_

    # After loss.backward() (and after any gradient accumulation):
    before, after, clipped = clip_grad_norm_(model.parameters(), max_norm=1.0)

``clip_grad_norm_`` computes the global norm of every *distinct* parameter
gradient and, only when the norm is finite and strictly greater than
``max_norm``, scales every gradient by ``max_norm / norm`` in place so the
resulting global norm equals ``max_norm``.  The return value is a
:class:`ClipGradResult`, i.e. the 3-tuple ``(norm_before, norm_after,
clipped)`` with named/mapping access as well.

Semantics edge cases
--------------------
* Zero total norm (every gradient is ``0``): nothing is scaled and the result
  is ``(0.0, 0.0, False)``.
* Norm at or below ``max_norm``: gradients are left untouched and
  ``norm_after == norm_before`` with ``clipped is False``.  The comparison is
  strict (``norm > max_norm``), so a norm exactly equal to the threshold is
  not clipped.
* Non-finite norms (any ``NaN``/``Inf`` gradient): clipping is defined only
  for *finite* norms, so the gradients are left exactly as they are and the
  reported norms propagate the ``NaN``/``Inf``.  Pass
  ``error_if_nonfinite=True`` to raise ``RuntimeError`` instead (PyTorch
  parity).
* Shared parameters listed more than once (the same ``Value`` reached through
  several module paths or repeated in the iterable) are de-duplicated by
  object identity on the first-seen order: they contribute to the norm once
  and are scaled once.  Pass ``deduplicate=False`` for literal
  occurrence-by-occurrence (PyTorch's behaviour when the *same tensor* is
  passed repeatedly in the parameter list).
* An empty parameter set yields ``(0.0, 0.0, False)`` instead of raising.

Memory and time
---------------
The norm and the scaling are streaming passes over the parameters: only
scalar accumulators live during the math.  De-duplication uses one identity
set plus the ordered unique list; for a million distinct parameters that is
roughly a 40--55 MiB transient (one set table and one pointer list), and no
per-gradient list of floats or squared values is ever materialised.
"""

import math

__all__ = [
    "ClipGradResult",
    "global_grad_norm",
    "clip_grad_norm_",
    "clip_grad_norm",
    "clip_gradient_norm_",
    "clip_gradient_norm",
]


class ClipGradResult(tuple):
    """Result of :func:`clip_grad_norm_`.

    A 3-tuple ``(norm_before, norm_after, clipped)`` so it unpacks directly::

        norm_before, norm_after, clipped = clip_grad_norm_(params, 1.0)

    and additionally exposes the fields by attribute
    (``.norm_before`` / ``.norm_after`` / ``.clipped``), by the common
    PyTorch-style aliases (``.total_norm``, ``.did_clip``, ...) and by string
    key (``result["norm_before"]``).
    """

    __slots__ = ()

    _KEY_TO_INDEX = {
        "norm_before": 0,
        "norm_before_value": 0,
        "before": 0,
        "pre_norm": 0,
        "norm_pre": 0,
        "total_norm": 0,
        "total_norm_before": 0,
        "original_norm": 0,
        "norm_after": 1,
        "norm_after_value": 1,
        "after": 1,
        "post_norm": 1,
        "norm_post": 1,
        "clipped_norm": 1,
        "total_norm_after": 1,
        "new_norm": 1,
        "clipped": 2,
        "clipped_flag": 2,
        "did_clip": 2,
        "is_clipped": 2,
        "was_clipped": 2,
        "clip_applied": 2,
        "has_clipped": 2,
        "is_clipping": 2,
    }

    def __new__(cls, norm_before, norm_after, clipped):
        return super().__new__(
            cls,
            (float(norm_before), float(norm_after), bool(clipped)),
        )

    # -- primary field names -------------------------------------------------
    @property
    def norm_before(self):
        """Global norm before clipping (``NaN``/``Inf`` if a gradient is non-finite)."""
        return self[0]

    @property
    def norm_after(self):
        """Global norm of the gradients after the (possibly skipped) scaling."""
        return self[1]

    @property
    def clipped(self):
        """``True`` iff a proportional scaling was actually applied."""
        return self[2]

    # -- convenience aliases -------------------------------------------------
    total_norm = norm_before
    pre_norm = norm_before
    original_norm = norm_before
    post_norm = norm_after
    clipped_norm = norm_after
    new_norm = norm_after
    did_clip = clipped
    is_clipped = clipped
    was_clipped = clipped
    clip_applied = clipped

    def __getitem__(self, key):
        if isinstance(key, str):
            try:
                return tuple.__getitem__(self, self._KEY_TO_INDEX[key])
            except KeyError:
                raise KeyError(key) from None
        return tuple.__getitem__(self, key)

    # Mapping-style access for callers that treat the result as a small
    # record (``result.get("clipped")``, ``dict(result.items())``).
    def get(self, key, default=None):
        try:
            return self[key]
        except (KeyError, IndexError):
            return default

    def keys(self):
        return ("norm_before", "norm_after", "clipped")

    def values(self):
        return tuple(self)

    def items(self):
        return (
            ("norm_before", self[0]),
            ("norm_after", self[1]),
            ("clipped", self[2]),
        )

    def __contains__(self, key):
        return key in self._KEY_TO_INDEX if isinstance(key, str) else False

    def to_dict(self):
        """Plain-data mapping ``{"norm_before", "norm_after", "clipped"}``."""
        return dict(self.items())

    def __repr__(self):
        return (
            "ClipGradResult("
            f"norm_before={self[0]!r}, norm_after={self[1]!r}, "
            f"clipped={self[2]!r})"
        )


# ---------------------------------------------------------------------------
# Parameter collection / de-duplication
# ---------------------------------------------------------------------------

_TYPE_ERROR_MSG = (
    "parameters must be a micrograd Module (with parameters()), a single "
    "Value, or an iterable of Value objects; got {got!r}"
)


def _collect_parameters(parameters, deduplicate):
    """Return the ordered list of ``Value`` parameters to operate on.

    Accepts a :class:`~micrograd.nn.Module`, a single
    :class:`~micrograd.engine.Value`, or any iterable of ``Value`` (including
    nested iterables such as a list of parameter lists).  When
    ``deduplicate`` is true the same object repeated via aliases is kept only
    at its first occurrence (identity, first-seen order).
    """
    # Lazy import keeps clip.py importable from the bottom of engine.py
    # without an import cycle.
    from micrograd.engine import Value

    if isinstance(parameters, Value):
        source = (parameters,)
    else:
        parameters_fn = getattr(parameters, "parameters", None)
        if callable(parameters_fn):
            # Module.parameters() returns the parameter sequence (a list in
            # this engine); iterate it directly.
            source = parameters_fn()
        elif isinstance(parameters, (list, tuple)):
            # Concrete sequence: use it directly (no extra copy that would
            # count against the memory budget at million-parameter scale).
            source = parameters
        else:
            # Any other iterable (generator, ...): iterate it once instead
            # of materialising a second top-level list.
            try:
                source = iter(parameters)
            except TypeError:
                raise TypeError(
                    _TYPE_ERROR_MSG.format(got=type(parameters).__name__)
                ) from None

    params = []
    seen = set() if deduplicate else None
    for candidate in source:
        if isinstance(candidate, Value):
            items = (candidate,)
        elif isinstance(candidate, (str, bytes, bytearray)):
            raise TypeError(
                "parameter iterables must contain micrograd Value objects, "
                f"not {type(candidate).__name__!r}"
            )
        else:
            try:
                items = iter(candidate)
            except TypeError:
                raise TypeError(
                    _TYPE_ERROR_MSG.format(got=type(candidate).__name__)
                ) from None

        for p in items:
            if not isinstance(p, Value):
                raise TypeError(
                    "expected a micrograd Value parameter, got "
                    f"{type(p).__name__!r}"
                )
            if deduplicate and p in seen:
                continue
            if deduplicate:
                seen.add(p)
            params.append(p)

    return params


def _norm_kind(norm_type):
    """Validate ``norm_type`` and return an internal kind tag."""
    if norm_type == 2 or norm_type == 2.0:
        return 2
    if norm_type == 1 or norm_type == 1.0:
        return 1
    try:
        if math.isinf(norm_type) and norm_type > 0:
            return float("inf")
    except TypeError:
        pass
    raise ValueError(
        "norm_type must be 1, 2 or float('inf') (L1/L2/max), got "
        f"{norm_type!r}"
    )


# ---------------------------------------------------------------------------
# Streaming norms (one scalar accumulator each)
# ---------------------------------------------------------------------------

def _l2_norm(params):
    sum_sq = 0.0
    max_abs = 0.0
    nan_seen = False
    for p in params:
        g = p.grad
        if math.isnan(g):
            nan_seen = True
        abs_g = abs(g)
        if abs_g > max_abs:
            max_abs = abs_g
        sum_sq += g * g
    if nan_seen:
        return math.nan
    if math.isfinite(sum_sq):
        return math.sqrt(sum_sq)
    # A square overflowed even though every gradient is finite (e.g. a
    # 1e200 gradient): rescale before squaring so the norm stays finite.
    if math.isfinite(max_abs) and max_abs > 0.0:
        scale = max_abs
        scaled_sq = 0.0
        for p in params:
            q = p.grad / scale
            scaled_sq += q * q
        return scale * math.sqrt(scaled_sq)
    # A real +/-Inf gradient (or an overflow the rescale cannot fix).
    return math.inf


def _l1_norm(params):
    total = 0.0
    for p in params:
        g = p.grad
        if math.isnan(g):
            return math.nan
        total += abs(g)
    return total


def _linf_norm(params):
    largest = 0.0
    for p in params:
        g = p.grad
        if math.isnan(g):
            return math.nan
        abs_g = abs(g)
        if abs_g > largest:
            largest = abs_g
    return largest


_NORM_FNS = {2: _l2_norm, 1: _l1_norm, float("inf"): _linf_norm}


# ---------------------------------------------------------------------------
# In-place scaling plus measurement of the realised post-clip norm
# ---------------------------------------------------------------------------

def _scale_l2(params, coef):
    post_sq = 0.0
    for p in params:
        new_grad = p.grad * coef
        p.grad = new_grad
        post_sq += new_grad * new_grad
    if math.isfinite(post_sq):
        return math.sqrt(post_sq)
    return None


def _scale_l1(params, coef):
    post_total = 0.0
    for p in params:
        new_grad = p.grad * coef
        p.grad = new_grad
        post_total += abs(new_grad)
    return post_total


def _scale_linf(params, coef):
    post_max = 0.0
    for p in params:
        new_grad = p.grad * coef
        p.grad = new_grad
        abs_new = abs(new_grad)
        if abs_new > post_max:
            post_max = abs_new
    return post_max


_SCALE_FNS = {2: _scale_l2, 1: _scale_l1, float("inf"): _scale_linf}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def global_grad_norm(parameters, norm_type=2.0, *, deduplicate=True):
    """Return the global norm of the parameters' current gradients.

    This is the norm-only entry point (no mutation).  Accepts the same
    parameter forms and de-duplication policy as :func:`clip_grad_norm_`.
    """
    kind = _norm_kind(norm_type)
    params = _collect_parameters(parameters, deduplicate)
    return _NORM_FNS[kind](params)


def clip_grad_norm_(
    parameters,
    max_norm=1.0,
    norm_type=2.0,
    error_if_nonfinite=False,
    *,
    deduplicate=True,
):
    """Clip the global gradient norm of ``parameters`` in place.

    Parameters
    ----------
    parameters:
        A :class:`~micrograd.nn.Module` (its ``parameters()`` are used), a
        single :class:`~micrograd.engine.Value`, or an iterable of ``Value``
        objects (nested iterables are flattened).
    max_norm:
        Maximum allowed global norm (non-negative finite number).  Gradients
        are scaled only when the computed norm is finite and strictly
        greater than this value.
    norm_type:
        ``2``/``2.0`` for the L2 norm (default, matching PyTorch), ``1`` for
        the L1 norm, or ``float("inf")`` for the maximum absolute gradient.
    error_if_nonfinite:
        If true, raise :class:`RuntimeError` when the total norm is ``NaN``
        or ``Inf`` (PyTorch parity).  When false (default), non-finite
        gradients are left untouched and the non-finite norm is returned.
    deduplicate:
        If true (default), repeated references to the same ``Value`` are
        counted and scaled once.  Set false for literal per-occurrence
        semantics.

    Returns
    -------
    ClipGradResult
        ``(norm_before, norm_after, clipped)``: the norm before the
        operation, the realised norm afterwards, and whether scaling was
        applied.  Also supports attribute and string-key access.
    """
    if isinstance(max_norm, bool) or not isinstance(max_norm, (int, float)):
        raise TypeError(
            f"max_norm must be a non-negative number, got {max_norm!r}"
        )
    max_norm = float(max_norm)
    if math.isnan(max_norm) or max_norm < 0.0:
        raise ValueError(
            f"max_norm must be a finite non-negative number, got {max_norm!r}"
        )
    kind = _norm_kind(norm_type)

    params = _collect_parameters(parameters, deduplicate)
    norm_before = _NORM_FNS[kind](params)

    if error_if_nonfinite and not math.isfinite(norm_before):
        raise RuntimeError(
            "global gradient norm is non-finite "
            f"({norm_before!r}); NaN/Inf gradients were left unchanged"
        )

    if math.isfinite(norm_before) and norm_before > max_norm:
        scale = max_norm / norm_before
        norm_after = _SCALE_FNS[kind](params, scale)
        if norm_after is None:
            # Extremely large values made the realised norm overflow; the
            # mathematically scaled norm is still the right report.
            norm_after = norm_before * scale
        return ClipGradResult(norm_before, norm_after, True)

    # Zero norm, within threshold, or non-finite (with the default policy):
    # the gradients are not touched at all.
    return ClipGradResult(norm_before, norm_before, False)


# PyTorch's older functional-style name; in this engine both names operate
# in place and return the same ClipGradResult contract.
clip_grad_norm = clip_grad_norm_

# Spelling variants kept as aliases for convenience.
clip_gradient_norm_ = clip_grad_norm_
clip_gradient_norm = clip_grad_norm_
