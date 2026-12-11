import importlib.util
import unittest

# calculate_metrics needs numpy, which the scheduler CI does not install.
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
if HAS_NUMPY:
    from measurement.calculate_metrics import (
        calculate_decision_overhead,
        calculate_output_agreement,
        calculate_task_slowdown,
    )
needs_numpy = unittest.skipUnless(HAS_NUMPY, "requires numpy")


def run(tasks, logs=None):
    """tasks: {task_id: (duration_ms, [(response, completion_tokens, decision_us), ...])}"""
    return {
        "logs": logs,
        "tasks": {
            task_id: {
                "status": "success",
                "timing_metadata": {"task_duration_ms": duration},
                "requests": [
                    {
                        "request_id": f"{task_id}-{i}", "status": "success",
                        "response": response,
                        "token_usage": {"completion_tokens": tokens},
                        **({"decision_us": us} if us is not None else {}),
                    }
                    for i, (response, tokens, us) in enumerate(requests)
                ],
            }
            for task_id, (duration, requests) in tasks.items()
        },
    }


@needs_numpy
class DecisionOverheadTests(unittest.TestCase):
    def test_none_when_not_recorded(self):
        self.assertIsNone(calculate_decision_overhead(run({"a": (1, [("x", 1, None)])})))

    def test_summarizes_logged_and_per_request_times(self):
        results = run(
            {"a": (1, [("x", 1, 10.0), ("y", 1, 30.0)])},
            logs={"evictions": 0, "decision_us": [5.0, 10.0, 30.0]},
        )
        overhead = calculate_decision_overhead(results)
        self.assertEqual(overhead["all_decisions_us"]["count"], 3)
        self.assertEqual(overhead["all_decisions_us"]["max"], 30.0)
        self.assertEqual(overhead["dispatching_decisions_us"]["p50"], 20.0)


@needs_numpy
class OutputAgreementTests(unittest.TestCase):
    def test_counts_identical_outputs_and_token_difference(self):
        baseline = run({"a": (1, [("x", 10, None), ("done", 10, None)]),
                        "b": (1, [("y", 20, None)])})
        ours = run({"a": (1, [("x", 10, None), ("done", 10, None)]),
                    "b": (1, [("z", 18, None)])})
        agreement = calculate_output_agreement(ours, baseline)
        self.assertEqual(agreement["common_requests"], 3)
        self.assertEqual(agreement["identical_responses"], 2)
        self.assertEqual(agreement["identical_final_responses"], 1)
        self.assertEqual(agreement["compared_tasks"], 2)
        self.assertAlmostEqual(agreement["completion_tokens_difference_pct"], -5.0)

    def test_skips_failed_requests(self):
        baseline = run({"a": (1, [("x", 1, None)])})
        ours = run({"a": (1, [("x", 1, None)])})
        ours["tasks"]["a"]["requests"][0]["status"] = "timeout"
        self.assertIsNone(calculate_output_agreement(ours, baseline))


@needs_numpy
class TaskSlowdownTests(unittest.TestCase):
    def test_compares_shorter_and_longer_halves(self):
        one, three = [("r", 1, None)], [("r", 1, None)] * 3
        baseline = run({"s1": (100, one), "s2": (100, one), "l1": (100, three), "l2": (100, three)})
        ours = run({"s1": (200, one), "s2": (300, one), "l1": (110, three), "l2": (130, three)})
        slowdown = calculate_task_slowdown(ours, baseline)
        self.assertEqual(slowdown["compared_tasks"], 4)
        self.assertAlmostEqual(slowdown["shorter_half_slowdown_median"], 2.5)
        self.assertAlmostEqual(slowdown["longer_half_slowdown_median"], 1.2)
        self.assertEqual(slowdown["longer_half_min_requests"], 3)
        self.assertAlmostEqual(slowdown["max_slowdown"], 3.0)


if __name__ == "__main__":
    unittest.main()
