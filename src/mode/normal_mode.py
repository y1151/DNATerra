"""The profile-driven simulation, in manuscript order."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
import logging
from pathlib import Path

import numpy as np

from ..generation.parallel import run_chunks
from ..generation.sampling import ProfileEventSource
from ..io.profiles import read_profile
from ..io.reference import ReferenceInfo, scan_reference
from ..model.profile import CompiledProfile, compile_profile
from ..planning.event_budgets import EventBudgets, prepare_event_budgets
from ..planning.generate_read_depth import build_copy_counts
from ..planning.parallel_chunks import build_dense_chunk_plan
from ..planning.partition_processing_range import ChunkPlan
from .workspace import RunWorkspace


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreparedProfileRun:
    reference: ReferenceInfo
    profile: CompiledProfile
    plan: ChunkPlan
    budgets: EventBudgets | None
    covered: int
    covered_cv: float | None


def prepare_profile_run(common, profile_spec, directory: Path, *, stage=nullcontext,
                        record_inputs=None, build_plan=None) -> PreparedProfileRun:
    """Compile the model and form one plan and event budget for the full library."""
    settings = common.settings
    with stage("profile_input"):
        raw_profile = read_profile(profile_spec.profile_id, use_kmer=profile_spec.use_kmer)
        if record_inputs is not None:
            record_inputs(profile=raw_profile.fingerprints)
    with stage("reference"):
        reference = scan_reference(common.reference, common.reference_count)
        if record_inputs is not None:
            record_inputs(reference=reference.fingerprint)
    with stage("profile"):
        profile = compile_profile(raw_profile, profile_spec, reference.seq_length, settings=settings)
        del raw_profile
    with stage("coverage"):
        copy_counts = build_copy_counts(
            reference.n_records, profile, seed=common.seed, work_dir=directory,
            batch_size=settings.copy_count_batch_size,
        )
    with stage("plan"):
        if build_plan is None:
            plan = build_dense_chunk_plan(
                copy_counts.counts, common.reads_per_chunk, directory, workers=max(1, common.workers - 1),
            )
        else:
            plan = build_plan(copy_counts.counts, common.reads_per_chunk, directory)
    covered = copy_counts.covered
    covered_cv = copy_counts.cv
    del copy_counts
    with stage("budgets"):
        budgets = (
            prepare_event_budgets(
                plan, profile.total_rates, seed=common.seed, work_dir=directory,
                binomial_read_threshold=settings.binomial_read_threshold,
            )
            if plan.n_chunks else None
        )
    return PreparedProfileRun(reference, profile, plan, budgets, covered, covered_cv)


def run_normal(common, profile_spec):
    profile_spec = profile_spec.resolve(common.settings)
    with RunWorkspace(common, "profile", profile_spec) as run:
        prepared = prepare_profile_run(
            common, profile_spec, run.preparation, stage=run.stage, record_inputs=run.record_inputs,
        )
        reference, profile, plan, budgets = prepared.reference, prepared.profile, prepared.plan, prepared.budgets
        covered, covered_cv = prepared.covered, prepared.covered_cv
        event_source = ProfileEventSource(profile, budgets) if budgets is not None else None
        run.begin_generation(plan, coverage_sampler=asdict(profile.depth_distribution))
        with run.stage("generation"):
            accepted, workers = run_chunks(
                plan, reference, event_source, common, run.path, resume=run.reuse_chunks,
            )
        mean_position_rates = np.diff(profile.type_cdf, axis=1, prepend=0).mean(axis=0) * 1000
        summary = dict(
            coverage_sampler=profile.depth_distribution.sampler_report(),
            mean_position_rates_per_1000_reference_nt=dict(zip(
                ("substitution", "insertion", "deletion"), map(float, mean_position_rates)
            )),
            id=profile.profile_id,
            distribution=profile.dist,
            requested_mean=profile.mean,
            effective_cv=profile.effective_cv,
            target_dropout=profile.dropout,
            budget_hypergeometric_positions=budgets.hypergeometric_positions if budgets else 0,
            budget_binomial_positions=budgets.binomial_positions if budgets else 0,
            realized_dropout=(reference.n_records - covered) / reference.n_records,
            covered_references=covered,
            realized_mean_all=plan.total_reads / reference.n_records,
            realized_mean_covered=plan.total_reads / covered if covered else None,
            realized_cv_covered=covered_cv,
            use_kmer=profile.use_kmer,
        )
        fallback_subs = fallback_ins = 0
        if profile.use_kmer:
            for chunk in accepted:
                fallback_subs += chunk.kmer_fallback_substitutions
                fallback_ins += chunk.kmer_fallback_insertions
            summary["kmer_fallback_substitutions"] = fallback_subs
            summary["kmer_fallback_insertions"] = fallback_ins
        if profile.dist == "beta":
            params = profile.depth_distribution.params
            summary["beta_min"] = params["low"]
            summary["beta_max"] = params["low"] + params["scale"]
        result = run.finish(reference, plan, accepted, workers, summary)
        if fallback_subs or fallback_ins:
            logger.info(
                "Profile %s used single-base probabilities for %d substitutions and %d insertions with empty 4-mer rows",
                profile.profile_id, fallback_subs, fallback_ins,
            )
        return result
