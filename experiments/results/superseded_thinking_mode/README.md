# Superseded: Qwen3-14B / Qwen3-32B records from harness v2 (thinking mode, 96-token cap)

These 27 files (1,920 episodes) were produced with the chat template's default thinking mode
and `max_new_tokens=96`. Under that cap neither model ever reached an answer; `parse_amount`
fell back to the last integer of a truncated `<think>` block, so 0% of their actions are
computed values and 13-22% are digit-prefixes of a number in the prompt (audit_truncation.py).
They are EXCLUDED from every number in the paper and kept for the record. The replacement
records (harness v3, `enable_thinking=False`, replies stored) are in `../verda3/`.
