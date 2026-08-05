"""The bare ``lfx serve`` host for the shared v2 workflow router.

Gives the standalone lfx runtime the same request/response contract as the
langflow backend ``POST /api/v2/workflows`` for the ``sync`` and ``stream``
execution modes. serve mounts the shared router under the same ``/api/v2`` path
(see ``create_multi_serve_app``), so a client switches runtimes by changing the
host, not the URL.

Background and public modes stay backend-only: they need a database, job queue,
and auth model that stateless ``lfx serve`` does not have. ``ServeWorkflowHost``
declares ``supports_background = False`` so the durable branch is structurally
unreachable and the router never registers job endpoints.

The env-neutral execution/SSE glue lives in :mod:`lfx.workflow.router`; this
module only supplies the serve-specific host (in-memory ``FlowRegistry`` lookup
plus api-key auth) and a thin route-registration helper.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException, status

from lfx.cli.serve_identity import ServingIdentityContext, resolve_serving_identity
from lfx.run._defaults import apply_run_defaults
from lfx.utils.flow_validation import validate_flow_for_current_settings
from lfx.workflow.host import ResolvedFlow, WorkflowHostBase

if TYPE_CHECKING:
    from fastapi import Request

    from lfx.workflow.converters import ParsedWorkflowRun


class ServeWorkflowHost(WorkflowHostBase):
    """No-db, single-tenant host backed by the in-memory ``FlowRegistry``.

    ``supports_background = False`` makes the durable path unreachable;
    ``supports_request_overrides = False`` rejects tweaks/data/files/partial-run
    boundaries with 422 (request-level ``globals`` are the exception: they need no
    graph rebuild, so the lfx-default run/stream path applies them as
    request-scoped variables). ``authorize`` / ``session`` inherit the base no-op
    / yield-``None`` defaults.
    """

    supports_background = False
    supports_request_overrides = False

    def __init__(self, registry, verify_api_key) -> None:
        self._registry = registry
        self._verify_api_key = verify_api_key

    async def resolve_caller(self, request: Request) -> Any:
        """Validate the api key, then resolve the caller identity, returning the verified user id (or ``None``).

        Reuses ``verify_api_key``'s ``APIKeyQuery`` / ``APIKeyHeader`` extraction by
        resolving them off the request, so the serve-key 401 behavior is identical.
        Then reads the caller identity via the app's identity verifier, matching the
        ``resolve_identity`` dependency the ``/run`` endpoints use: a bad token is
        rejected (401) before execution, and ``off`` mode returns ``None`` (no
        per-user attribution). The returned user id is threaded into the run via
        ``_run_user_id`` so v2 workflows honor identity like ``/run`` does.
        """
        from lfx.cli.serve_app import api_key_header, api_key_query

        query_param = await api_key_query(request)
        header_param = await api_key_header(request)
        self._verify_api_key(request, query_param, header_param)

        return resolve_serving_identity(request.app.state.identity_verifier, request.headers)

    def _run_user_id(self, caller: Any) -> str | None:
        """Return the storage-safe projection of the opaque gateway identity."""
        if not isinstance(caller, ServingIdentityContext):
            return None
        return caller.execution_user_id

    def _prepare_execution(
        self,
        parsed: ParsedWorkflowRun,
        flow: ResolvedFlow,
        caller: Any,
    ) -> tuple[ParsedWorkflowRun, str | None]:
        """Bind serving memory to identity + public session without exposing the key."""
        if not isinstance(caller, ServingIdentityContext) or not caller.enabled:
            return parsed, None

        public_session_id = caller.public_session_id(parsed.session_id, flow.flow_id)
        execution_session_id = caller.execution_session_id(parsed.session_id, flow.flow_id)
        execution = replace(parsed, session_id=execution_session_id)
        user_id = caller.execution_user_id
        apply_run_defaults(
            flow.graph,
            session_id=execution_session_id,
            user_id=user_id,
            overwrite_user_id=user_id is not None,
            overwrite_session_id=True,
        )
        return execution, public_session_id

    async def get_flow(self, flow_id: str, caller: Any) -> ResolvedFlow:  # noqa: ARG002
        hit = self._registry.get(flow_id)
        if hit is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error": "flow not found", "code": "FLOW_NOT_FOUND", "flow_id": flow_id},
            )
        graph, _meta = hit
        # Per-request isolation: never mutate the shared cached graph. deepcopy
        # drops graph.context, so re-stamp the registry's env policy.
        validate_flow_for_current_settings(graph)
        graph_copy = deepcopy(graph)
        self._registry.stamp(graph_copy)
        return ResolvedFlow(flow_id=flow_id, graph=graph_copy, session_id_default=flow_id)
