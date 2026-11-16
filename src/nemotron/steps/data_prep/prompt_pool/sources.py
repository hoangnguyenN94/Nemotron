# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prompt sources from public datasets, read at pinned revisions.

Each loader takes its config block and the pool seed and returns pool records (``common._record`` layout; tool-use
rows add ``tools``). ``decon_text`` / ``dedup_text`` (optional) replace the last user turn for decontamination and
deduplication; ``build_pool`` removes them.

- ``gsm8k``: grade-school math (train split; the test split is an eval).
- ``guru``: IFM/guru-RL-92k, multi-domain RL prompts; one file per domain (math, logic, tables, code, ...).
- ``webinstruct``: TIGER-Lab/WebInstruct-verified, short verifiable answers, sampled evenly per subject.
- ``ifmulti``: allenai/IF_multi_constraints_upto5, IFEval-checkable constraints (``ifeval:`` reference).
- ``toolpivot``: NeMo Gym's Pivot RL sets, next-action tool-use steps (``toolcall:`` reference).
- ``areal_tau2``: AReaL-tau2-data's SFT split, next-action steps in τ²-bench-style domains.
- ``nemotron_agentic``: Nemotron-Agentic-v1 ``interactive_agent``, next-action steps with grounded calls.
- ``when2call``: When2Call's preference split: call a tool, ask, or decline.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from nemotron.steps.data_prep.prompt_pool import common
from nemotron.steps.data_prep.prompt_pool.common import BOXED_SUFFIX, IFEVAL_IDS, IFEVAL_PREFIX

GSM8K = "openai/gsm8k"
GURU = "IFM/guru-RL-92k"
WEBINSTRUCT = "TIGER-Lab/WebInstruct-verified"
IFMULTI = "allenai/IF_multi_constraints_upto5"
AREAL = "inclusionAI/AReaL-tau2-data"
WHEN2CALL = "nvidia/When2Call"
NEMOTRON_AGENTIC = "nvidia/Nemotron-Agentic-v1"
TOOLPIVOT = {
    "conv": ("nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1", "train.jsonl"),
    "fc": ("nvidia/Nemotron-RL-Agentic-Function-Calling-Pivot-v1", "train.jsonl"),
}


# ---------------------------------------------------------------------------
# math / STEM / instruction following
# ---------------------------------------------------------------------------


def load_gsm8k(cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    rows = common._read_parquet(common._download(GSM8K, "main/train-00000-of-00001.parquet", cfg.get("revision")))
    indexed = list(enumerate(rows))
    common.AVAILABLE["gsm8k"] += len(indexed)
    return [
        common._record(
            "gsm8k", i, "math/gsm8k", r["question"].strip() + BOXED_SUFFIX, r["answer"].split("####")[-1].strip()
        )
        for i, r in common._sample(indexed, cfg["count"], seed, "gsm8k")
    ]


def load_guru(cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """Per file (``files: {name: count | {count, max_pass_rate, min_pass_rate, answer_types, gold_check}}``):
    ``*_pass_rate`` bounds the source's reference-model pass rate; ``answer_types`` is an allow-list of
    ``extra_info.answer_type``; ``gold_check`` keeps code rows whose own reference solution passes their tests."""
    out = []
    for name, spec in cfg["files"].items():
        spec = spec if isinstance(spec, dict) else {"count": spec}
        if not spec["count"]:
            continue
        rows = common._read_parquet(common._download(GURU, f"train/{name}.parquet", cfg.get("revision")))
        domain = name.rsplit("_", 1)[0].replace("__", "/")  # "logic__zebra_puzzle_1.3k" -> "logic/zebra_puzzle"
        indexed = [
            (i, r)
            for i, r in enumerate(rows)
            if ("max_pass_rate" not in spec or (r.get("qwen3_30b_pass_rate") or 0.0) <= spec["max_pass_rate"])
            and ("min_pass_rate" not in spec or (r.get("qwen3_30b_pass_rate") or 0.0) >= spec["min_pass_rate"])
            and ("answer_types" not in spec or (r.get("extra_info") or {}).get("answer_type") in spec["answer_types"])
            and (not name.startswith("codegen__") or code_reference(r) is not None)
        ]
        if spec.get("gold_check"):
            indexed = gold_passing(indexed, name)
        common.AVAILABLE[f"guru:{name}"] += len(indexed)
        for i, r in common._sample(indexed, spec["count"], seed, name):
            user = [m for m in r["prompt"] if m["role"] == "user"]
            ref = (
                code_reference(r)
                if name.startswith("codegen__")
                else (r.get("reward_model") or {}).get("ground_truth")
            )
            out.append(
                common._record(
                    "guru",
                    f"{name}:{i}",
                    domain,
                    user[-1]["content"].strip(),
                    ref,
                    qwen3_30b_pass_rate=r.get("qwen3_30b_pass_rate"),
                )
            )
    return out


def gold_solution(r: dict[str, Any]) -> str | None:
    """A Guru codegen row's own reference solution as a fenced reply (``completion``, else ``solutions[0]``)."""
    sol = r.get("completion")
    if not sol:
        sols = r.get("solutions")
        if isinstance(sols, str):
            try:
                sols = json.loads(sols)
            except ValueError:
                sols = None
        sol = sols[0] if isinstance(sols, list) and sols else None
    if not sol:
        return None
    return sol if "```" in sol else f"```python\n{sol}\n```"


def gold_passing(indexed: list[tuple[int, dict[str, Any]]], name: str, workers: int = 32) -> list[tuple[int, dict]]:
    """The rows whose own reference solution passes their tests (broken or format-mismatched tests would reward
    wrong programs or punish right ones)."""
    from concurrent.futures import ThreadPoolExecutor

    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.codeexec import passes

    def ok(x: tuple[int, dict[str, Any]]) -> bool:
        gold = gold_solution(x[1])
        return bool(gold) and passes(code_reference(x[1]), gold)

    with ThreadPoolExecutor(workers) as ex:
        keep = list(ex.map(ok, indexed))
    print(f"{name}: {sum(keep)}/{len(indexed)} rows pass with their own solution", flush=True)
    return [x for x, k in zip(indexed, keep) if k]


def code_reference(r: dict[str, Any]) -> str | None:
    """A Guru codegen row's unit tests as a ``code:`` reference: LeetCode ``check(candidate)`` asserts (functional),
    or stdin/stdout pairs. Rows whose tests call a named function on parsed arguments (``fn_name``) and rows without
    usable tests give None."""
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.codeexec import CODE_PREFIX

    gt = (r.get("reward_model") or {}).get("ground_truth")
    try:
        gt = json.loads(gt) if isinstance(gt, str) else gt
    except ValueError:
        return None
    if not isinstance(gt, dict):
        return None
    if gt.get("functional") and r.get("entry_point"):
        return CODE_PREFIX + json.dumps(
            {"kind": "functional", "test": gt["functional"], "entry_point": r["entry_point"]}
        )
    ins, outs = gt.get("inputs"), gt.get("outputs")
    if gt.get("fn_name") or (r.get("extra_info") or {}).get("function_name") or not ins or not outs:
        return None
    if len(ins) != len(outs) or not all(isinstance(x, str) for x in ins + outs):
        return None
    return CODE_PREFIX + json.dumps({"kind": "stdio", "inputs": ins, "outputs": outs})


def load_webinstruct(cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """``per_category`` rows per subject; ``exclude_answer_types`` drops answer types."""
    rows = common._read_parquet(
        common._download(WEBINSTRUCT, "data/train-00000-of-00001.parquet", cfg.get("revision"))
    )
    skip = set(cfg.get("exclude_answer_types", []))
    by_category = defaultdict(list)
    for r in rows:
        if r["answer_type"] not in skip:
            by_category[r["category"]].append(r)
    common.AVAILABLE["webinstruct"] += sum(len(v) for v in by_category.values())
    out = []
    for category in sorted(by_category):
        for r in common._sample(by_category[category], cfg["per_category"], seed, f"webinstruct:{category}"):
            out.append(
                common._record(
                    "webinstruct",
                    r["id"],
                    f"stem/{category}",
                    r["question"].strip() + BOXED_SUFFIX,
                    r["answer"],
                    answer_type=r["answer_type"],
                    difficulty=r["difficulty"],
                )
            )
    return out


def load_ifmulti(cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """Instruction-following prompts whose every constraint IFEval's checkers can verify.

    ``count`` prompts, English only (≥ 98% ASCII letters), at most ``max_constraints`` constraints each.
    ``exclude_prior: n`` drops the n prompts an earlier pool with the same seed sampled (a disjoint extra set);
    ``focus_ids`` / ``focus_share``: that share of the sample from prompts with at least one of these constraints.
    ``decon_text`` is the task with the constraint sentences removed (the templates are shared with IFEval)."""
    import ast

    rows = common._read_parquet(common._download(IFMULTI, "data/train-00000-of-00001.parquet", cfg.get("revision")))
    keep = []
    for r in rows:
        users = [m for m in r["messages"] if m["role"] == "user"]
        if len(users) != 1 or common._ascii_share(users[0]["content"]) < 0.98:
            continue
        try:
            gt = ast.literal_eval(r["ground_truth"])
        except (ValueError, SyntaxError):
            continue
        gt = gt[0] if isinstance(gt, list) else gt
        ids, kwargs = gt.get("instruction_id") or [], gt.get("kwargs") or []
        if (
            not ids
            or len(ids) > cfg.get("max_constraints", 5)
            or not set(ids) <= IFEVAL_IDS
            or len(kwargs) != len(ids)
        ):
            continue
        keep.append(
            (
                r,
                users[0]["content"].strip(),
                ids,
                [{k: v for k, v in (kw or {}).items() if v is not None} for kw in kwargs],
            )
        )
    if cfg.get("exclude_prior"):
        prior = {id(x[0]) for x in common._sample(keep, cfg["exclude_prior"], seed, "ifmulti")}
        keep = [x for x in keep if id(x[0]) not in prior]
    tag = "ifmulti-extra" if cfg.get("exclude_prior") else "ifmulti"
    common.AVAILABLE[tag] += len(keep)
    if cfg.get("focus_ids"):
        focus = [x for x in keep if set(x[2]) & set(cfg["focus_ids"])]
        rest = [x for x in keep if not set(x[2]) & set(cfg["focus_ids"])]
        n_focus = min(len(focus), round(cfg["count"] * cfg.get("focus_share", 0.5)))
        chosen = common._sample(focus, n_focus, seed, tag + "-focus") + common._sample(
            rest, cfg["count"] - n_focus, seed, tag
        )
    else:
        chosen = common._sample(keep, cfg["count"], seed, tag)
    out = []
    for r, text, ids, kwargs in chosen:
        doc = {"key": r["key"], "prompt": text, "instruction_id_list": ids, "kwargs": kwargs}
        task = text
        for c in (r.get("constraint") or "").split("\t"):
            task = task.replace(c.strip(), " ") if c.strip() else task
        rec = common._record("ifmulti", r["key"], f"if/{len(ids)}", text, IFEVAL_PREFIX + json.dumps(doc))
        rec["decon_text"] = task
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# tool use (next-action steps; ``toolcall:`` reference)
# ---------------------------------------------------------------------------

# Tool names of the held-out agent benchmarks (τ²-bench airline / retail / telecom; airline, IT service desk and
# medical HR scenarios): a row offering two or more of them is dropped, as are rows from look-alike policy domains.
BENCH_TOOLS = frozenset(
    {
        # τ²-bench airline / retail / telecom
        "book_reservation", "cancel_reservation", "get_flight_status", "get_reservation_details", "get_user_details",
        "list_all_airports", "search_direct_flight", "search_onestop_flight", "send_certificate",
        "update_reservation_baggages", "update_reservation_flights", "update_reservation_passengers",
        "cancel_pending_order", "exchange_delivered_order_items", "find_user_id_by_email",
        "find_user_id_by_name_zip", "get_item_details", "get_order_details", "get_product_details",
        "list_all_product_types", "modify_pending_order_address", "modify_pending_order_items",
        "modify_pending_order_payment", "modify_user_address", "return_delivered_order_items", "disable_roaming",
        "enable_roaming", "get_available_plan_ids", "get_bills_for_customer", "get_customer_by_id",
        "get_customer_by_name", "get_customer_by_phone", "get_data_usage", "get_details_by_id", "resume_line",
        "send_payment_request", "suspend_line", "refuel_data", "transfer_to_human_agents",
        # airline / IT service desk / medical HR scenarios
        "add_baggage_allowance", "add_meal_request", "add_to_standby", "assign_seat", "get_disruption_info",
        "get_reservation", "issue_hotel_voucher", "issue_meal_voucher", "issue_travel_credit", "process_refund",
        "rebook_flight", "search_rebooking_options", "add_affected_user", "assign_sla_tier", "attach_diagnostic_log",
        "attempt_account_unlock", "attempt_password_reset", "check_desk_availability", "check_existing_outage",
        "check_hardware_entitlement", "check_room_availability", "create_incident_ticket", "get_asset_record",
        "get_troubleshooting_guide", "initiate_asset_recovery", "initiate_otp_auth", "mark_resolved",
        "verify_employee_auth", "add_visa_dependent", "check_pto_eligibility", "confirm_shift_swap",
        "get_dea_record", "get_license_record", "get_privilege_record", "get_provider_profile", "get_pto_balance",
        "get_shift_record", "get_timesheet_record", "get_visa_record", "notify_credentialing_committee",
    }
)  # fmt: skip
BENCH_DOMAINS = re.compile(
    r"airline|airways|flight|aviation|telecom|wireless|mobile (carrier|phone|network)|cell(ular)? (phone|service)|"
    r"e-?commerce|online (store|shop|retail)|retail|\bit\b|help ?desk|service desk|tech(nical)? support|"
    r"human resources|\bhr\b|credential|hospital (staff|workforce)",
    re.I,
)


def policy_domain(system: str) -> str:
    """The business a customer-service policy prompt is written for: the first line after its last ``<policy>``
    tag, without "Agent Policy" ("Senior Comfort Care Agent Policy" -> "Senior Comfort Care")."""
    s = system[system.rfind("<policy>") + 8 :] if "<policy>" in system else system
    m = re.search(r"^\s*(?:#+\s*|\*\*)?([^\n*#]{3,90}?)\s*(?:\*\*)?\s*$", s, re.M)
    title = (m.group(1) if m else "").strip()
    return re.sub(r"\s*(Agent\s+)?Polic(y|ies).*$", "", title, flags=re.I).strip()[:60] or "?"


def load_toolpivot(cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """Next-action tool-use rows from NeMo Gym's Pivot RL sets: conversational customer service (``conv``) and
    general function calling (``fc``).

    Per file (``files: {conv: {...}, fc: {...}}``): ``count`` rows; at most ``per_group`` per policy domain (``conv``)
    or tool family (``fc``, the first tool's name prefix) and one step per conversation; ``pass_rate`` [lo, hi] (the
    source's reference-model pass rate, where present); ``call_share`` of the rows whose expected action is a tool
    call; ``max_chars`` on the rendered conversation + tools; ``path`` / ``revision`` of the file. Rows from
    benchmark-like domains or offering two or more benchmark tool names are dropped, and so are rows whose expected
    tool is not offered."""
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.toolcall import TOOLCALL_PREFIX, chat_messages, chat_tools

    out = []
    for name, spec in cfg["files"].items():
        repo, filename = TOOLPIVOT[name]
        path = Path(spec["path"]) if spec.get("path") else common._download(repo, filename, spec.get("revision"))
        lo, hi = spec.get("pass_rate", [0.0, 1.0])
        groups: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
        with open(path) as f:
            for i, line in enumerate(f):
                r = json.loads(line)
                params = r["responses_create_params"]
                if r.get("pass_rate") is not None and not lo <= r["pass_rate"] <= hi:
                    continue
                tools = chat_tools(params.get("tools") or [])
                names = {t["function"]["name"] for t in tools}
                messages = chat_messages(params["input"])
                if not messages or messages[-1]["role"] == "assistant" or len(names & BENCH_TOOLS) >= 2:
                    continue
                system = next((m["content"] for m in messages if m["role"] == "system"), "")
                group = (
                    policy_domain(system)
                    if name == "conv"
                    else re.split(r"[_\-]", sorted(names)[0])[0]
                    if names
                    else "?"
                )
                if name == "conv" and BENCH_DOMAINS.search(group):
                    continue
                if len(json.dumps(messages)) + len(json.dumps(tools)) > spec.get("max_chars", 24000):
                    continue
                ea = r["expected_action"]
                if any(
                    e.get("type") == "function_call" and e.get("name") not in names
                    for e in (ea if isinstance(ea, list) else [ea])
                ):
                    continue  # the expected tool is not offered: unsolvable
                groups[group].append(
                    (
                        i,
                        dict(
                            trajectory=r.get("trajectory_id"),
                            messages=messages,
                            tools=tools,
                            expected=ea,
                            call=(ea[0] if isinstance(ea, list) else ea).get("type") == "function_call",
                            pass_rate=r.get("pass_rate"),
                        ),
                    )
                )
        # one step per conversation, then at most per_group per group, calls and messages in the asked proportion
        rng = random.Random(f"{seed}:toolpivot:{name}")
        cand = []
        for group in sorted(groups):
            seen, rows = set(), []
            items = groups[group]
            rng.shuffle(items)
            for i, x in items:
                if x["trajectory"] not in seen:
                    seen.add(x["trajectory"])
                    rows.append((group, i, x))
            cand.append(rows[: spec.get("per_group", 25)])
        flat = [x for rows in cand for x in rows]
        n_call = round(spec["count"] * spec.get("call_share", 2 / 3))
        calls = [x for x in flat if x[2]["call"]]
        msgs = [x for x in flat if not x[2]["call"]]
        common.AVAILABLE[f"toolpivot:{name}:call"] += len(calls)
        common.AVAILABLE[f"toolpivot:{name}:message"] += len(msgs)
        chosen = common._sample(calls, n_call, seed, f"toolpivot:{name}:call")
        chosen += common._sample(msgs, spec["count"] - len(chosen), seed, f"toolpivot:{name}:msg")
        if len(chosen) < spec["count"]:  # too few message steps: top up with more calls
            taken = {id(x) for x in chosen}
            chosen += common._sample(
                [x for x in calls if id(x) not in taken], spec["count"] - len(chosen), seed, f"toolpivot:{name}:call+"
            )
        for group, i, x in chosen:
            rec = common._record(
                "toolpivot",
                f"{name}:{i}",
                f"tool/{name}",
                "",
                TOOLCALL_PREFIX + json.dumps(x["expected"]),
                group=group,
                pass_rate=x["pass_rate"],
                expected_kind="call" if x["call"] else "message",
            )
            rec["messages"], rec["tools"] = x["messages"], x["tools"]
            rec["decon_text"] = "\n".join(m["content"] for m in x["messages"] if m["role"] in ("system", "user"))
            rec["dedup_text"] = json.dumps(x["messages"])
            out.append(rec)
    return out


def _chat_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tool calls as chat-completions entries (``arguments`` a JSON string) from either {name, arguments} or
    {id, type, function: {name, arguments}}."""
    out = []
    for c in calls or []:
        f = c.get("function") or c
        args = f.get("arguments")
        out.append(
            {
                "id": c.get("id"),
                "type": "function",
                "function": {
                    "name": f["name"],
                    "arguments": args if isinstance(args, str) else json.dumps(args or {}),
                },
            }
        )
    return out


def areal_view(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """An AReaL τ² conversation as the agent saw it: the user's own device-tool calls (telecom) and their results are
    dropped, and so is the source models' reasoning."""
    out, caller, pending, n = [], None, [], 0
    for m in messages:
        role = m["role"]
        if role == "tool":
            if caller == "assistant":
                tid = pending.pop(0) if pending else f"call_{n}"
                out.append({"role": "tool", "tool_call_id": tid, "content": str(m.get("content") or "")})
            continue
        if role == "user":
            caller = "user" if m.get("tool_calls") else caller
            if m.get("content"):
                out.append({"role": "user", "content": m["content"]})
            continue
        if role == "assistant":
            caller = "assistant" if m.get("tool_calls") else caller
            msg = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("tool_calls"):
                msg["tool_calls"] = _chat_calls(m["tool_calls"])
                for c in msg["tool_calls"]:  # AReaL's {name, arguments} calls carry no id
                    if not c.get("id"):
                        n += 1
                        c["id"] = f"call_{n}"
                pending = [c["id"] for c in msg["tool_calls"]]
            out.append(msg)
            continue
        out.append({"role": role, "content": m.get("content") or ""})
    return out


def areal_domain(r: dict[str, Any]) -> str:
    """airline / retail from the dialogue id (``airline_dialog_42``); the telecom rows have bare numeric ids, so the
    domain is read from the policy in the system prompt."""
    sid = str(r["metadata"].get("source_dialog_id", ""))
    if sid.split("_")[0] in ("airline", "retail", "telecom"):
        return sid.split("_")[0]
    system = (r["messages"][0].get("content") or "").lower() if r["messages"] else ""
    return "airline" if "airline" in system else "retail" if "retail" in system else "telecom"


def load_areal_tau2(cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """AReaL-tau2-data's SFT split (synthetic τ²-domain conversations on new databases): each row is a conversation so
    far plus the next agent turn. Kept: rows labelled correct (``metadata.correct`` 1, reward 1); at most
    ``steps_per_dialog`` steps per source dialogue; ``count`` rows. The agent's tools are τ²'s own for the domain
    (``tools_file``: ``{"domains": {name: {"tools": [...]}}}``; the rows carry none). The next turn is the reference: a
    tool call, or a message."""
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.toolcall import TOOLCALL_PREFIX

    tools = {d: v["tools"] for d, v in json.loads(Path(cfg["tools_file"]).read_text())["domains"].items()}
    path = (
        Path(cfg["path"]) if cfg.get("path") else common._download(AREAL, "tau2_sft_train.jsonl", cfg.get("revision"))
    )
    by_dialog: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    with open(path) as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            meta = r.get("metadata") or {}
            if meta.get("correct") != 1 or (meta.get("reward") or 0) < 1:
                continue
            by_dialog[meta.get("source_dialog_id", str(i))].append((i, r))
    rng = random.Random(f"{seed}:areal")
    k = cfg.get("steps_per_dialog", 1)
    picked = [x for _, v in sorted(by_dialog.items()) for x in rng.sample(v, min(k, len(v)))]
    common.AVAILABLE["areal_tau2"] += len(picked)
    out = []
    for i, r in common._sample(picked, cfg["count"], seed, "areal"):
        domain = areal_domain(r)
        if domain not in tools:
            continue
        a = r["answer"]
        if a.get("tool_calls"):
            calls = _chat_calls(a["tool_calls"])
            exp = [
                {"type": "function_call", "name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                for c in calls
            ]
            ref, kind = (exp[0] if len(exp) == 1 else exp), "call"
        elif (a.get("content") or "").strip():
            ref, kind = {"type": "message", "content": a["content"]}, "message"
        else:
            continue
        rec = common._record(
            "areal_tau2",
            i,
            f"tool/areal_{domain}",
            "",
            TOOLCALL_PREFIX + json.dumps(ref),
            expected_kind=kind,
            dialog=r["metadata"].get("source_dialog_id"),
        )
        rec["messages"], rec["tools"] = areal_view(r["messages"]), tools[domain]
        rec["decon_text"] = "\n".join(
            [r["metadata"].get("reason_for_call") or ""]
            + [m["content"] for m in rec["messages"] if m["role"] == "user"]
        )
        rec["dedup_text"] = json.dumps(rec["messages"])
        out.append(rec)
    return out


def _leaf_values(v: Any) -> list[str]:
    """The non-empty scalar leaves of a tool call's arguments, as strings (booleans and nulls left out)."""
    if isinstance(v, dict):
        return [x for y in v.values() for x in _leaf_values(y)]
    if isinstance(v, list):
        return [x for y in v for x in _leaf_values(y)]
    if v is None or isinstance(v, bool):
        return []
    s = str(v).strip()
    return [s] if s else []


def grounded(call: dict[str, Any], context: str) -> bool:
    """Every argument value of the call appears in the conversation so far (case-insensitive): the step's reference
    can be reached from what the model has seen."""
    args = call["function"]["arguments"]
    try:
        args = json.loads(args) if isinstance(args, str) else (args or {})
    except json.JSONDecodeError:
        return False
    low = context.lower()
    return all(v.lower() in low for v in _leaf_values(args))


def agentic_view(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """An OpenAI-format agent conversation without the source model's reasoning."""
    out = []
    for m in messages:
        msg = {"role": m["role"], "content": m.get("content") or ""}
        if m.get("tool_calls"):
            msg["tool_calls"] = _chat_calls(m["tool_calls"])
        if m.get("tool_call_id"):
            msg["tool_call_id"] = m["tool_call_id"]
        out.append(msg)
    return out


def load_nemotron_agentic(cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """Nemotron-Agentic-v1 ``interactive_agent``: multi-turn customer-service conversations under a written policy with
    tools. Each agent turn is a next-action step (conversation so far → that turn as the reference). Kept: tool-call
    steps whose call is ``grounded`` in the conversation so far, and message steps; conversations offering two or more
    τ²-bench tool names (``tau2_tools_file``) are dropped; at most ``steps_per_dialog`` steps per conversation;
    ``count`` rows, ``call_share`` of them tool calls."""
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.toolcall import TOOLCALL_PREFIX

    tau2 = set()
    if cfg.get("tau2_tools_file"):
        for d in json.loads(Path(cfg["tau2_tools_file"]).read_text())["domains"].values():
            tau2 |= {(t.get("function") or t).get("name") for t in d["tools"]}
    path = (
        Path(cfg["path"])
        if cfg.get("path")
        else common._download(NEMOTRON_AGENTIC, cfg.get("file", "data/interactive_agent.jsonl"), cfg.get("revision"))
    )
    rng, k = random.Random(f"{seed}:nagentic"), cfg.get("steps_per_dialog", 2)
    calls, msgs = [], []
    with open(path) as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            tools = r.get("tools") or []
            if len({(t.get("function") or t).get("name") for t in tools} & tau2) >= 2:
                continue
            view = agentic_view(r["messages"])
            steps = []
            for j, m in enumerate(view):
                if m["role"] != "assistant" or j == 0:
                    continue
                prefix = view[:j]
                if m.get("tool_calls"):
                    context = " ".join(p["content"] + " " + json.dumps(p.get("tool_calls") or []) for p in prefix)
                    if not all(grounded(c, context) for c in m["tool_calls"]):
                        continue
                    exp = [
                        {
                            "type": "function_call",
                            "name": c["function"]["name"],
                            "arguments": c["function"]["arguments"],
                        }
                        for c in m["tool_calls"]
                    ]
                    steps.append(("call", exp[0] if len(exp) == 1 else exp, prefix, j))
                elif m["content"].strip():
                    steps.append(("message", {"type": "message", "content": m["content"]}, prefix, j))
            for kind, ref, prefix, j in rng.sample(steps, min(k, len(steps))):
                rec = common._record(
                    "nagentic",
                    f"{r.get('uuid', i)}:{j}",
                    "tool/nagentic",
                    "",
                    TOOLCALL_PREFIX + json.dumps(ref),
                    expected_kind=kind,
                )
                rec["messages"], rec["tools"] = prefix, tools
                rec["decon_text"] = "\n".join(p["content"] for p in prefix if p["role"] == "user")
                rec["dedup_text"] = json.dumps(prefix)
                (calls if kind == "call" else msgs).append(rec)
    common.AVAILABLE["nemotron_agentic:call"] += len(calls)
    common.AVAILABLE["nemotron_agentic:message"] += len(msgs)
    n_calls = round(cfg["count"] * cfg.get("call_share", 2 / 3))
    return common._sample(calls, n_calls, seed, "nagentic:call") + common._sample(
        msgs, cfg["count"] - n_calls, seed, "nagentic:msg"
    )


_W2C_TYPES = {
    "dict": "object",
    "str": "string",
    "int": "integer",
    "float": "number",
    "bool": "boolean",
    "list": "array",
    "tuple": "array",
    "set": "array",
    "any": "string",
}


def _schema_types(x: Any) -> Any:
    """When2Call's tool schemas use Python type names (dict, str, int, 'List[str]'): mapped to JSON schema types."""
    if isinstance(x, dict):
        y = {k: _schema_types(v) for k, v in x.items()}
        if isinstance(y.get("type"), str):
            t = y["type"].split("[")[0].split(",")[0].strip().lower()
            y["type"] = _W2C_TYPES.get(
                t, t if t in ("object", "string", "integer", "number", "boolean", "array") else "string"
            )
        return y
    if isinstance(x, list):
        return [_schema_types(v) for v in x]
    return x


def load_when2call(cfg: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """When2Call's preference split: a user request + tools, and the chosen next action: a tool call
    (``<TOOLCALL>[...]</TOOLCALL>``), or a reply that asks for missing information / says no tool fits. ``count`` rows,
    ``call_share`` of them tool calls (the rest replies)."""
    from nemotron.steps.rl.nemo_rl.anchored_rlvr.plugin.toolcall import TOOLCALL_PREFIX

    path = (
        Path(cfg["path"])
        if cfg.get("path")
        else common._download(WHEN2CALL, "train/when2call_train_pref.jsonl", cfg.get("revision"))
    )
    calls, msgs = [], []
    for i, r in enumerate(common._read_jsonl(path)):
        a = (r.get("chosen_response") or {}).get("content") or ""
        tools = [
            {"type": "function", "function": _schema_types(json.loads(t) if isinstance(t, str) else t)}
            for t in r.get("tools") or []
        ]
        m = re.search(r"<TOOLCALL>(.*?)</TOOLCALL>", a, re.S)
        if m:
            try:
                parsed = json.loads(m.group(1))
            except ValueError:
                continue
            exp = [
                {"type": "function_call", "name": c["name"], "arguments": json.dumps(c.get("arguments") or {})}
                for c in parsed
            ]
            if not exp or any(e["name"] not in {t["function"].get("name") for t in tools} for e in exp):
                continue
            calls.append((i, r, tools, exp[0] if len(exp) == 1 else exp, "call"))
        elif a.strip():
            msgs.append((i, r, tools, {"type": "message", "content": a}, "message"))
    common.AVAILABLE["when2call:call"] += len(calls)
    common.AVAILABLE["when2call:message"] += len(msgs)
    n_call = round(cfg["count"] * cfg.get("call_share", 0.5))
    out = []
    chosen = common._sample(calls, n_call, seed, "w2c:call") + common._sample(
        msgs, cfg["count"] - min(n_call, len(calls)), seed, "w2c:msg"
    )
    for i, r, tools, ref, kind in chosen:
        rec = common._record(
            "when2call", i, "tool/when2call", "", TOOLCALL_PREFIX + json.dumps(ref), expected_kind=kind
        )
        rec["messages"], rec["tools"] = [{"role": m["role"], "content": m["content"]} for m in r["messages"]], tools
        rec["decon_text"] = "\n".join(m["content"] for m in r["messages"] if m["role"] == "user")
        rec["dedup_text"] = json.dumps(rec["messages"]) + json.dumps(ref)
        out.append(rec)
    return out
