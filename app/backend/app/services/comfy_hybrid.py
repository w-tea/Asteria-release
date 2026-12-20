"""Place the custom integrator on each selected pass, never on a shared checkpoint."""
import json
from app.schemas.hybrid import HybridSettings


def attach_hybrid(workflow: dict, settings: dict, mapping) -> None:
    targets = [(key, node["inputs"]) for key, node in workflow.items()
               if node.get("inputs", {}).get("sampler_name") == "asteria_hybrid"]
    if not targets:
        return
    plan = HybridSettings.model_validate(settings.get("hybrid") or {})
    next_id = max((int(k) for k in workflow if k.isdecimal()), default=0) + 1
    for key, inputs in targets:
        owner = inputs
        scheduler = inputs.get("scheduler")
        if "model" not in inputs:
            # SamplerCustomAdvanced owns a separate guider and scheduler.
            custom, = [n["inputs"] for n in workflow.values()
                       if n.get("inputs", {}).get("sampler") == [key, 0]]
            owner = workflow[str(custom["guider"][0])]["inputs"]
            schedule = workflow[str(custom["sigmas"][0])]["inputs"]
            scheduler = schedule.get("scheduler", "flux2")
        offset = inputs.get("start_at_step", 0)
        total = inputs["steps"] if "end_at_step" in inputs else None
        payload = dict(settings=plan.curve.model_dump(mode="json"), first_sampler=plan.first_sampler,
                       version=plan.version, offset=offset, total_steps=total, scheduler=scheduler)
        wrapper = str(next_id)
        next_id += 1
        workflow[wrapper] = {"class_type": mapping.class_type("hybrid_model", "AsteriaHybridModel"),
                             "inputs": {"model": owner["model"], "plan": json.dumps(payload, allow_nan=False)}}
        owner["model"] = [wrapper, 0]
        # Euler requests the native, unmodified sigma sequence. The model wrapper
        # supplies the actual KSAMPLER before the integration and receipt hooks.
        inputs["sampler_name"] = "euler"
