# Research working agreement

This repository's research direction is set by the user. Treat the user's latest instructions, materials, results, and intended deployment setting as the primary context for choosing what to study and build. If an older note in this repository conflicts with them, follow the user and update the plan accordingly.

The `papers/LOCAL_*.md` files are historical working notes. Their rejected ideas, novelty boundaries, and statements that a direction is "not established" are not standing decisions or stop rules. Do not repeatedly re-litigate those boundaries or let literature matching dominate the research agenda. Read them only when they help answer a specific current question.

Prior work is a source of mechanisms, code, measurements, and possible extensions. A paper that studies a related idea in another setting does not by itself rule out a single-GPU MoE inference contribution. Compare actual assumptions, bottlenecks, implementation, and measured behavior when that comparison matters.

Work forward from the user's research goals: formulate substantive model, system, or framework hypotheses; implement and test them; measure inference outcomes such as TTFT, TPOT, throughput, memory use, and transfer behavior under relevant workloads. Use quality measurements to check whether model changes remain useful, without making NLL the sole research objective.

State measured results accurately and distinguish them from hypotheses. Keep limitations and literature checks in the relevant experiment record; surface them in discussion when they affect a decision or claim. Do not present absence of a matching search result as proof of novelty, and do not present historical caution as a reason to stop exploration.
