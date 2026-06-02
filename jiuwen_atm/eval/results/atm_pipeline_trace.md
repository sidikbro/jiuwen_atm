# ATM Pipeline Trace — Production Run

**Final status:** `committed`
**Total events:** 22
**Wall time:** 178.27s

## Pipeline phases observed

- `warmup_begin`: 1 event(s)
- `warmup_complete`: 1 event(s)
- `warmup_phase_done`: 1 event(s)
- `overload_inject_begin`: 1 event(s)
- `overload_state`: 1 event(s)
- `shadow_mode_enter`: 1 event(s)
- `tick`: 3 event(s)
- `shadow_pass_complete`: 1 event(s)
- `live_mode_enter`: 1 event(s)
- `live_tick`: 3 event(s)
- `coordinator_wrapper_applied`: 1 event(s)
- `validation_window_begin`: 1 event(s)
- `post_task_metric`: 5 event(s)
- `validation_window_complete`: 1 event(s)

## Key transitions

- **warmup_complete**: `tau=0.02`, `warmup_done=True`, `n_observations=20`
- **overload_state**: `b_i=0.3393`, `tau=0.02`, `role_entropy=1.9244`, `tool_error_rate=0.3`, `queue_depth=8.5`
- **shadow_pass_complete**: `contract_id=`, `I3_satisfied=True`
- **coordinator_wrapper_applied**: `parent_agent_id=Research_Agent`, `parent_agent_type=coordinator_node`, `parent_tools=[]`, `sub_agents=['Research_Scraper', 'Research_Synthesiser']`, `routing_policy=sequential_pipeline`, `a2a_address_preserved=True`
- **validation_window_complete**: `committed=True`, `profile_id=mc_1780398643_9bab48`