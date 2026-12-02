from __future__ import annotations
import time
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from .model_client import JsonModelClient
from ..version import PIPELINE_ROUTE
from .token_usage import summarize_api_usage
from .types import AuditCase, ModelSpec, PipelineContext, ModuleResult
from ..module.refundauditor import (AGENT_FRAMEWORK, PROMPT_VERSION, FINAL_DECIDER_MODULE, MAX_QUESTIONS_PER_ROUND,
                                   MAX_RECHECK_ROUNDS, RefundAuditorAgent, VisualExtractor, validate_options,
                                   decider_result)
from ..module.realtime_expert import RealtimeVisualExpert

class AuditPipeline:

    def __init__(self, *, visual_expert_detector, with_review: bool | None = None,
                 max_recheck_rounds: int = MAX_RECHECK_ROUNDS,
                 max_questions_per_round: int = MAX_QUESTIONS_PER_ROUND) -> None:
        if visual_expert_detector is None:
            raise ValueError("An online AIGI expert is required")
        self.with_review = with_review
        self.visual_expert_detector = visual_expert_detector
        validate_options(max_recheck_rounds=max_recheck_rounds,
                         max_questions_per_round=max_questions_per_round)
        self.max_recheck_rounds = max_recheck_rounds
        self.max_questions_per_round = max_questions_per_round
        self.options = {'max_recheck_rounds': max_recheck_rounds,
                        'max_questions_per_round': max_questions_per_round, 'with_review': with_review}

    def modules(self, case: AuditCase | None = None):
        return [VisualExtractor(with_review=self.with_review),
                RealtimeVisualExpert(self.visual_expert_detector),
                RefundAuditorAgent(**self.options)]

    def run_case(self, case: AuditCase, model: ModelSpec, client: JsonModelClient) -> dict:
        started = time.time()
        context = PipelineContext(model=model)
        extractor, expert, agent = self.modules(case)
        branch_contexts = [PipelineContext(model=model), PipelineContext(model=model)]
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix='initial-evidence') as pool:
            futures = [
                pool.submit(module.run, case, branch_context, client)
                for module, branch_context in zip((extractor, expert), branch_contexts)
            ]
            results = []
            for module, future in zip((extractor, expert), futures):
                try:
                    results.append(future.result())
                except Exception as exc:
                    results.append(ModuleResult(module=module.name, status='error', error=str(exc),
                                                failure_state=type(exc).__name__))
        for result, branch_context in zip(results, branch_contexts):
            context.add_result(result)
            context.api_usage.extend(branch_context.api_usage)
        try:
            for result in agent.run(case, context, client):
                context.add_result(result)
        except Exception as exc:
            context.add_result(ModuleResult(module=agent.name, status='error', error=str(exc),
                                            failure_state=type(exc).__name__))
            try:
                decision_case = replace(case, review_texts=[], review_text_state='none') if self.with_review is False else case
                final = agent._run_decider(decision_case, context, context, client)
            except Exception as final_exc:
                final = decider_result(case, context, decider_error=final_exc)
            context.add_result(final)
        final = context.results.get(FINAL_DECIDER_MODULE)
        stage_errors = [{'module': result.module, 'error': result.error, 'failure_state': result.failure_state}
                        for result in context.results.values() if result.status == 'error']
        case_record = case.to_json()
        case_record['enabled_modules'] = ['visual_expert', 'extractor', 'mllm_authenticity', 'authenticity_evidence']
        case_record['enabled_modules'].extend(['verifier', 'targeted_supplement', 'verifier_update'])
        case_record['enabled_modules'].append('final_decider')
        case_record['expected_outputs'] = {'needs_extractor': True, 'needs_verifier': True,
                                           'needs_recheck_update': True, 'needs_final_decision': True}
        claim_available = bool(self.with_review is not False and case.merged_review_text())
        return {'case': case_record, 'model': {'name': model.name, 'provider': model.provider, 'model_id': model.model_id}, 'modules': {name: result.to_json() for name, result in context.results.items()}, 'evidence_ledger': context.evidence_ledger, 'api_usage': {'requests': context.api_usage, 'summary': summarize_api_usage(context.api_usage)}, 'pipeline_route': PIPELINE_ROUTE, 'agent_framework': AGENT_FRAMEWORK, 'prompt_version': PROMPT_VERSION, 'options': dict(self.options), 'input_capabilities': {'image_count': case.num_images, 'multiple_views': case.num_images > 1, 'claim_available': claim_available, 'claim_support_enabled': claim_available}, 'final_report': final.output if final else {}, 'error': self._first_error(context), 'stage_errors': stage_errors, 'degraded': bool(stage_errors), 'latency_ms': int((time.time() - started) * 1000)}

    @staticmethod
    def _first_error(context: PipelineContext) -> str | None:
        final = context.results.get(FINAL_DECIDER_MODULE)
        return None if final and final.status == 'ok' else f'final_decider: {final.error if final else "No final result"}'
