# CSE291A Course Project — Ready-Step Scheduling

## Ready-step priority and controlled release

I extended the Phase 1 FIFO scheduler to prioritize ready steps that can
finish a task. Once the oldest ready request reaches the aging threshold,
it gets the next available worker. I also added an optional limit on active
tasks to control when new tasks can start.

## Results

I compared the 1.0-second aging policy with tuned FIFO on held-out
workloads. Both used Qwen3-1.7B Q8_0 on an AWS NVIDIA L4 with two inference
slots and 4,096 total context tokens. Each value below is the median change
relative to FIFO across three paired seeds.

| Arrival pattern | Mean task completion time | p95 task completion time | Throughput |
| --- | ---: | ---: | ---: |
| Low load | +0.04% | +0.09% | ≈ unchanged |
| Sustained arrivals | **−14.72%** | −1.53% | −2.06% |
| Burst arrivals | **−16.60%** | +0.84% | −2.07% |

All held-out answers matched the expected outputs, and paired requests
generated the same number of tokens. The main comparison used an unlimited
active-task count. In a separate test with the same ready-step policy,
limiting active tasks to two reduced throughput by **57.9%** with a
0.716-second tool delay and **72.3%** with a 4.057-second tool delay,
relative to unlimited active tasks.

[Team integration runbook](docs/ready_step_integration.md) ·
[Experiment details and reproduction](docs/ready_tool_fairness.md) ·
[Paired results](artifacts/ready-step/fairness-summary.csv) ·
[Raw measurements](artifacts/ready-step/fairness-69-runs.tar.gz)
