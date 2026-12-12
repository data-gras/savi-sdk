"""Anything a SAVI wrapper does not wrap goes to the provider's own client, so calls SAVI does not count never fail."""
import copy


class PassThrough:
    # Path from the provider client to the object this wrapper stands in for, e.g. ("chat", "completions").
    _target_path: tuple = ()

    def __getattr__(self, name):
        # Only reached for names the wrapper lacks. Private names stay private: our own optional attributes
        # (_precheck, _send_masked) must read as missing, not as the provider's.
        if name.startswith("_"):
            raise AttributeError(name)
        target = self.__dict__.get("_inner")
        if target is None:
            raise AttributeError(name)
        for part in self._target_path:
            target = getattr(target, part)
        return getattr(target, name)


def mark_instrumented(inner) -> None:
    """Tell auto_instrument these resources already report through a wrapper, so a call is not counted twice."""
    inner.chat.completions._savi_instrumented = True
    responses = getattr(inner, "responses", None)
    if responses is not None:
        responses._savi_instrumented = True


def rebind(wrapper, new_inner):
    """A copy of a wrapper, and of every wrapper object it holds, pointed at another provider client."""
    clone = copy.copy(wrapper)
    clone._inner = new_inner
    for name, value in list(vars(clone).items()):
        if isinstance(value, PassThrough):
            setattr(clone, name, rebind(value, new_inner))
    return clone


def mark_anthropic_instrumented(inner) -> None:
    inner.messages._savi_instrumented = True


class ClientPassThrough(PassThrough):
    """For the top-level clients. with_options() and copy() return a SAVI client, so their calls are still counted."""
    _mark = staticmethod(mark_instrumented)

    def with_options(self, **kwargs):
        new_inner = self._inner.with_options(**kwargs)
        self._mark(new_inner)
        return rebind(self, new_inner)

    copy = with_options
