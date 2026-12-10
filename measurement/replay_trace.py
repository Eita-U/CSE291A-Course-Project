import asyncio
import pandas as pd
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from tqdm.auto import tqdm


async def replay_task(scheduler, task: pd.DataFrame, progress, counts, cache_prompt: bool = True, pre_gap_scale: float = 1.0) -> dict:
    start_utc = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    task_id = str(task.iloc[0]["session_id"])
    scope = getattr(scheduler, "task_scope", None)
    async with (scope(task_id) if scope else nullcontext()) as admission:
        return await _replay_admitted_task(scheduler, task, progress, counts,
                                          cache_prompt, pre_gap_scale,
                                          start_utc, started, admission)


async def _replay_admitted_task(scheduler, task, progress, counts, cache_prompt,
                                pre_gap_scale, start_utc, started, admission):
    results = []
    task = task.sort_values("step")

    for row in task.to_dict("records"):
        gap = float(row["pre_gap"]) * pre_gap_scale
        tqdm.write(f'{row["session_id"]} step={row["step"]}: pre_gap={gap:.3f}s')

        await asyncio.sleep(gap)
        result = await scheduler.submit({
            "request_id": f'{row["session_id"]}-step-{row["step"]}',
            "task_id": str(row["session_id"]),
            "step_id": int(row["step"]),
            "messages": row["input"],
            "generation_settings": {
                "max_tokens": int(row["output_length"]),
                "temperature": 0,
                "cache_prompt": cache_prompt
            },
        })
        result["target_output_tokens"] = int(row["output_length"])
        results.append(result)

        status = result["status"]
        if status == "failed":
            counts["failed"] += 1
        elif status == "timeout":
            counts["timeout"] += 1

        advance = 1 

        if status != "success":
            skipped = len(task) - len(results)
            counts["skipped"] += skipped
            advance += skipped

        progress.set_postfix(counts, refresh=False)
        progress.update(advance)

        if result["status"] != "success":
            break

    duration_ms = (time.perf_counter() - started) * 1000
    finish_utc = datetime.now(timezone.utc).isoformat()

    return {
        "task_id": str(task.iloc[0]["session_id"]),
        "status": results[-1]["status"] if results else "failed",
        "n_steps_completed": sum(result["status"] == "success" for result in results),
        "timing_metadata": {
            "task_start_time": start_utc,
            "task_finish_time": finish_utc,
            "task_duration_ms": duration_ms,
            "admission_wait_ms": admission.admission_wait_ms if admission else 0.0,
            "task_admitted_time": admission.admitted_time if admission else start_utc,
        },
        "requests": results,
    }


async def replay_trace(scheduler, tasks: dict[str, pd.DataFrame], cache_prompt: bool = True, pre_gap_scale: float = 1.0, arrival_interval = 0.0) -> dict[str, dict]:
    task_ids = list(tasks)

    counts = {"failed": 0, "timeout": 0, "skipped": 0}

    with tqdm(total=sum(len(task) for task in tasks.values()), desc="Replaying requests", unit="req") as progress:
        async def replay_after_delay(index, task_id):
            if index > 0 and arrival_interval > 0:
                await asyncio.sleep(index * arrival_interval)
            return await replay_task(
                scheduler, tasks[task_id], progress, counts,
                cache_prompt, pre_gap_scale,
            )

        results = await asyncio.gather(*(replay_after_delay(index, task_id) for index, task_id in enumerate(task_ids)))

    return dict(zip(task_ids, results))
