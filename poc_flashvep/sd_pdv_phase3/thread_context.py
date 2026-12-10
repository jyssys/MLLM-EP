"""Isolate the pinned Native forward and workspace state on two host threads."""

from contextlib import contextmanager
from threading import local


def isolate():
    from vllm import forward_context as forward
    from vllm.v1.worker import workspace

    if forward.track_batchsize:
        raise RuntimeError("Native debug batch-size logging synchronizes the GPU")
    if hasattr(forward, "_sd3_thread"):
        raise RuntimeError("The forward-context overlay was already installed")
    if (forward.get_forward_context.__code__.co_names.count("_forward_context") != 1
            or "_manager" not in workspace.current_workspace_manager.__code__.co_names):
        raise RuntimeError("Unexpected pinned runtime implementation for thread isolation")

    # Update the existing function objects. Import aliases in Native model,
    # attention and graph modules must use identical state boundaries.
    forward._sd3_thread = local()
    workspace._sd3_thread = local()

    def get_forward():
        context = getattr(_sd3_thread, "forward", None)
        if context is None:
            raise AssertionError("No forward context on this worker thread")
        return context

    def forward_available():
        return getattr(_sd3_thread, "forward", None) is not None

    def override_forward(forward_context):
        previous = getattr(_sd3_thread, "forward", None)
        _sd3_thread.forward = forward_context
        try:
            yield
        finally:
            _sd3_thread.forward = previous

    def get_workspace():
        override = getattr(_sd3_thread, "workspace", None)
        manager = _manager if override is None else override
        if manager is None:
            raise AssertionError("No workspace manager on this worker thread")
        return manager

    forward.get_forward_context.__code__ = get_forward.__code__
    forward.is_forward_context_available.__code__ = forward_available.__code__
    forward.override_forward_context.__wrapped__.__code__ = override_forward.__code__
    workspace.current_workspace_manager.__code__ = get_workspace.__code__

    @contextmanager
    def draft_workspace(manager):
        tls = workspace._sd3_thread
        before = getattr(tls, "workspace", None)
        tls.workspace = manager
        try:
            yield
        finally:
            tls.workspace = before

    return draft_workspace
