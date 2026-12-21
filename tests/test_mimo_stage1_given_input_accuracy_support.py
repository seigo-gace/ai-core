import unittest
from collections import Counter

from runtime.mimo_public_inference import SUPERPOWERS_REVISION
from runtime.mimo_stage1_gold_lock_given_input import (
    DEFAULT_GOLD_LOCK_PATH,
    DEFAULT_S12_RESULTS_DIR,
    load_gold_lock,
    load_s12_completion,
)
from runtime.mimo_stage1_given_input_accuracy_support import (
    BoundedTwoPassResult,
    ContradictionIssue,
    GivenInputAccuracySupportAdapter,
    build_first_pass_messages,
    build_compound_reasoning_support_plan,
    build_revision_messages,
    build_self_check_messages,
    classify_constraint_verification_states,
    deterministic_constraint_audit,
    extract_condition_relations,
    extract_explicit_constraints,
    given_input_verification_cue,
    histogram_constraint_kinds,
    parse_self_check_verdict,
    parse_self_check_diagnostics,
    prompts_contain_no_gold_leak,
    public_asset_receipt,
    run_bounded_two_pass,
    verified_constraint_count,
    model_self_correction_evidenced,
    select_self_check_policy,
    run_given_input_accuracy_support_receipt,
    _VERDICT_NO,
    _VERDICT_YES,
)
from runtime.mimo_given_input_difficulty import (
    plan_given_input_thinking_budget,
    reallocate_given_input_thinking_budget,
)


class PublicAssetReceiptTests(unittest.TestCase):
    def test_budget_reallocation_requires_verified_parts_and_has_no_fixed_64_floor(self):
        plan = plan_given_input_thinking_budget(
            question_text="How many items remain?",
            completion_max_tokens=1024,
            wire_enabled=True,
        )
        plan["server_cli_reasoning_budget_intent"] = 320
        unchanged = reallocate_given_input_thinking_budget(
            plan, total_parts=2, verified_parts=0, completion_max_tokens=1024
        )
        reduced = reallocate_given_input_thinking_budget(
            plan,
            total_parts=2,
            verified_parts=1,
            completion_max_tokens=1024,
            constraint_states=[
                {
                    "kind": "quantity_or_aggregate",
                    "status": "VERIFIED",
                    "reasoning_reduction_eligible": True,
                },
                {"kind": "quantity_or_aggregate", "status": "UNVERIFIED"},
            ],
        )
        self.assertEqual(unchanged["reallocated_budget"], plan["server_cli_reasoning_budget_intent"])
        self.assertEqual(reduced["reallocated_budget"], 160)

    def test_budget_reallocation_weights_unresolved_semantic_constraint(self):
        plan = plan_given_input_thinking_budget(
            question_text="What percentage remains after two sequential reductions?",
            completion_max_tokens=1024,
            wire_enabled=True,
        )
        result = reallocate_given_input_thinking_budget(
            plan,
            total_parts=10,
            verified_parts=9,
            completion_max_tokens=1024,
            constraint_states=[
                *(
                    {
                        "kind": "quantity_or_aggregate",
                        "status": "VERIFIED",
                        "reasoning_reduction_eligible": True,
                    }
                    for _ in range(9)
                ),
                {"kind": "percentage_or_rate", "status": "UNVERIFIED"},
            ],
        )
        self.assertTrue(result["weighted_reallocation"])
        self.assertEqual(result["unresolved_constraint_weight"], 3)
        self.assertGreater(result["reallocated_budget"], 1)
        self.assertEqual(
            result["reason"],
            "reallocate_remaining_budget_by_unresolved_constraint_complexity",
        )

    def test_budget_reallocation_without_weights_preserves_planner_budget(self):
        plan = plan_given_input_thinking_budget(
            question_text="What percentage remains after two sequential reductions?",
            completion_max_tokens=1024,
            wire_enabled=True,
        )
        result = reallocate_given_input_thinking_budget(
            plan,
            total_parts=10,
            verified_parts=9,
            completion_max_tokens=1024,
        )
        self.assertFalse(result["weighted_reallocation"])
        self.assertEqual(
            result["reallocated_budget"],
            plan["server_cli_reasoning_budget_intent"],
        )

    def test_format_verified_state_does_not_reduce_budget(self):
        plan = plan_given_input_thinking_budget(
            question_text="Which option is valid?",
            completion_max_tokens=1024,
            wire_enabled=True,
        )
        result = reallocate_given_input_thinking_budget(
            plan,
            total_parts=2,
            verified_parts=0,
            completion_max_tokens=1024,
            constraint_states=[
                {
                    "kind": "multiple_choice",
                    "status": "VERIFIED",
                    "verification_class": "format",
                    "reasoning_reduction_eligible": False,
                },
                {"kind": "quantity_or_aggregate", "status": "UNVERIFIED"},
            ],
        )
        self.assertEqual(
            result["reallocated_budget"],
            plan["server_cli_reasoning_budget_intent"],
        )

    def test_review_signal_preserves_initial_budget(self):
        plan = plan_given_input_thinking_budget(
            question_text="What percentage remains after two sequential reductions?",
            completion_max_tokens=1024,
            wire_enabled=True,
        )
        plan["server_cli_reasoning_budget_intent"] = 320
        result = reallocate_given_input_thinking_budget(
            plan,
            total_parts=2,
            verified_parts=1,
            completion_max_tokens=1024,
            constraint_states=[
                {
                    "kind": "last_letter_concatenation",
                    "status": "VERIFIED",
                    "reasoning_reduction_eligible": True,
                },
                {
                    "kind": "percentage_or_rate",
                    "status": "UNVERIFIED",
                    "reasoning_reduction_eligible": False,
                },
            ],
            preserve_for_review=True,
        )
        self.assertEqual(result["reallocated_budget"], 320)
        self.assertEqual(result["reason"], "preserve_initial_budget_for_adversarial_review")

    def test_planner_does_not_overrequest_tiny_completion_headroom(self):
        plan = plan_given_input_thinking_budget(
            question_text="What is the total?",
            completion_max_tokens=64,
            wire_enabled=True,
        )
        self.assertEqual(plan["answer_token_reserve"], 63)
        self.assertEqual(plan["server_cli_reasoning_budget_intent"], 1)

    def test_receipt_lists_superpowers_revision(self):
        receipt = public_asset_receipt()
        skills = {a["skill"] for a in receipt["assets"] if a.get("skill")}
        self.assertIn("verification-before-completion", skills)
        self.assertTrue(
            all(
                a.get("revision") == SUPERPOWERS_REVISION or "revision" not in a
                for a in receipt["assets"]
            )
        )

    def test_verification_cue_adapts_public_skill_without_tools(self):
        cue = given_input_verification_cue()
        self.assertEqual(cue["public_asset"]["skill"], "verification-before-completion")
        self.assertIn("verbatim question", cue["message"].casefold())
        self.assertIn("tools", cue["message"].casefold())
        self.assertIn("grading keys", cue["message"].casefold())

    def test_medium_question_does_not_skip_existing_self_check_after_thinking(self):
        q = (
            "The average wages of a worker during a fortnight comprising of 15 consecutive "
            "working days was $90 per day. During the first 7 days, his average wage was $87 "
            "per day and the average wage during the last 7 days was $92 per day. What was "
            "his wage on the 8th day? Answer Choices: (A) $83 (B) $92 (C) $90 (D) $97 (E) $104"
        )
        policy = select_self_check_policy(q, thinking_happened=True, deterministic_issue_count=0)
        self.assertEqual(policy["decision"], "self_check_required")
        self.assertEqual(policy["reason"], "difficulty_or_multi_condition")

    def test_easy_question_keeps_fast_path_after_thinking(self):
        policy = select_self_check_policy(
            "What is 2+2? Answer briefly.",
            thinking_happened=True,
            deterministic_issue_count=0,
        )
        self.assertEqual(policy["decision"], "self_check_skipped")

    def test_compound_plan_selects_existing_a_group_components_without_new_loop(self):
        q = (
            "John drives for 3 hours at 60 mph. He spends the first 2 hours in traffic, "
            "then drives for a half-hour at 30 mph, before covering the remaining time at 80 mph. "
            "How far is he from home?"
        )
        plan = build_compound_reasoning_support_plan(
            q,
            completion_max_tokens=1024,
            context_tokens=900,
            context_limit=16384,
            cache_prompt=True,
        )
        self.assertIn("difficulty_planner", plan["active_components"])
        self.assertIn("condition_dependency_integrity", plan["active_components"])
        self.assertIn("self_refine_critique", plan["active_components"])
        self.assertIn("self_debug_local_repair", plan["active_components"])
        self.assertEqual(plan["context_kv_linkage"]["action"], "verbatim_question_plus_existing_kv_reuse")
        self.assertFalse(plan["dynamic_budget_linkage"]["backend_application_claimed"])
        self.assertFalse(plan["bounded_execution"]["new_loop"])
        self.assertTrue(plan["checkpoint_continuation_linkage"]["always_persist_checkpoint"])
        self.assertEqual(plan["checkpoint_continuation_linkage"]["checkpoint_decision"], "skip_uncompressed")
        self.assertEqual(plan["checkpoint_continuation_linkage"]["computed_max_input_tokens"], 14336)

    def test_compound_plan_marks_overflow_compaction_as_candidate_only(self):
        plan = build_compound_reasoning_support_plan(
            "How many remain if 5 start and 2 are removed?",
            context_tokens=17000,
            context_limit=16384,
        )
        self.assertEqual(plan["context_kv_linkage"]["fit"], "over_limit")
        self.assertEqual(
            plan["context_kv_linkage"]["action"],
            "bounded_restore_then_native_compaction_candidate",
        )
        self.assertEqual(plan["context_kv_linkage"]["overflow_compaction"], "candidate_only_not_default")
        self.assertEqual(
            plan["checkpoint_continuation_linkage"]["checkpoint_decision"],
            "existing_policy_selects_backend_candidate_only",
        )


class ConstraintExtractionTests(unittest.TestCase):
    def test_extracts_prohibitions_and_quantities(self):
        q = (
            "Plain text only. Do not use tools. "
            "Alice has 3 apples and 2 oranges. How many fruits in total?"
        )
        kinds = {c.kind for c in extract_explicit_constraints(q)}
        self.assertIn("prohibition", kinds)
        self.assertIn("format", kinds)
        self.assertIn("quantity_or_aggregate", kinds)
        self.assertIn("visible_operands", kinds)

    def test_prompts_never_include_gold_markers(self):
        q = "How many items remain if you start with 5 and remove 2? Plain text only."
        for builder in (
            lambda: build_first_pass_messages(q),
            lambda: build_self_check_messages(q, "There are 3 items left."),
            lambda: build_revision_messages(
                q,
                "wrong",
                [],
            ),
        ):
            texts = [m["content"] for m in builder()]
            self.assertTrue(prompts_contain_no_gold_leak(texts))
            joined = "\n".join(texts).casefold()
            self.assertNotIn("published_appendix_gold", joined)

    def test_grading_gold_marker_still_detected_in_prompts(self):
        dirty = ["grading gold", "oracle answer"]
        for text in dirty:
            self.assertFalse(prompts_contain_no_gold_leak([text]))

    def test_model_phrase_correct_answer_is_not_prompt_leak(self):
        q = "Pick one. Answer Choices: (A) 1 (B) 2"
        ans = "The correct answer is **(A)**."
        msgs = build_self_check_messages(q, ans)
        self.assertTrue(prompts_contain_no_gold_leak([m["content"] for m in msgs]))

    def test_extracts_distance_and_ordered_state_transitions(self):
        q = (
            "John drives for 3 hours at 60 mph. He spends the first 2 hours in traffic, "
            "then drives for a half-hour at 30 mph, before covering the remaining time at 80 mph. "
            "How far is he from home?"
        )
        constraints = extract_explicit_constraints(q)
        kinds = {constraint.kind for constraint in constraints}
        self.assertIn("quantity_or_aggregate", kinds)
        self.assertIn("ordered_state_transitions", kinds)
        relations = extract_condition_relations(q)
        self.assertGreaterEqual(len(relations), 2)
        self.assertTrue(any(r["kind"] == "terminal_state_integrity" for r in relations))
        checklist = build_self_check_messages(q, "45 miles")[1]["content"]
        self.assertIn("ordered_state_transitions", checklist)
        self.assertIn("CONDITION DEPENDENCY CHECKLIST", checklist)

    def test_extracts_ordinal_ordered_state_transitions(self):
        q = (
            "The first train arrives after 10 minutes and stays 20 minutes. "
            "The second train arrives after the first leaves, the third arrives "
            "after the second leaves, and the fourth arrives after the third leaves. "
            "How long is the total wait?"
        )
        constraints = extract_explicit_constraints(q)
        ordered = [c for c in constraints if c.kind == "ordered_state_transitions"]
        self.assertEqual(len(ordered), 1)
        self.assertIn("first/second/third/fourth", ordered[0].text)
        self.assertIn("first train", ordered[0].source_span)

    def test_ordinal_transition_requires_state_change_signal(self):
        no_transition = "The first name is A, the second name is B, and the third name is C."
        self.assertNotIn(
            "ordered_state_transitions",
            {constraint.kind for constraint in extract_explicit_constraints(no_transition)},
        )

    def test_three_ordinal_states_are_not_labeled_as_four(self):
        q = (
            "The first stage takes one hour, the second stage takes two hours, "
            "and the third stage takes three hours. What is the total time?"
        )
        ordered = [
            constraint for constraint in extract_explicit_constraints(q)
            if constraint.kind == "ordered_state_transitions"
        ]
        self.assertEqual(len(ordered), 1)
        self.assertIn("first/second/third ordinal", ordered[0].text)


class DeterministicAuditTests(unittest.TestCase):
    def test_explicit_deterministic_evidence_can_produce_verified_state(self):
        q = (
            "Alice spends 20% of her budget, then 25% of the remaining budget. "
            "What is the percentage left for the rest?"
        )
        states = classify_constraint_verification_states(q, "60% remains.")
        percentage_states = [
            item for item in states if item["kind"] == "percentage_or_rate"
        ]
        self.assertEqual(len(percentage_states), 1)
        self.assertEqual(percentage_states[0]["status"], "VERIFIED")
        self.assertEqual(
            percentage_states[0]["verification_class"], "deterministic_solution"
        )
        self.assertTrue(percentage_states[0]["reasoning_reduction_eligible"])
        self.assertEqual(verified_constraint_count(states), 1)

    def test_format_verified_choice_does_not_reduce_reasoning_budget(self):
        q = (
            "Which route is valid? Answer Choices: (A) north (B) south "
            "(C) east (D) west"
        )
        states = classify_constraint_verification_states(q, "Option (B)")
        choice = next(item for item in states if item["kind"] == "multiple_choice")
        self.assertEqual(choice["status"], "VERIFIED")
        self.assertEqual(choice["verification_class"], "format")
        self.assertFalse(choice["reasoning_reduction_eligible"])
        self.assertEqual(verified_constraint_count(states), 0)

    def test_three_stage_percentage_chain_is_not_marked_verified(self):
        q = (
            "Spend 20% first, then 25% of the remaining, then 50% of the remaining. "
            "What percentage of the remaining is left?"
        )
        states = classify_constraint_verification_states(q, "30% remains.")
        percentage = [
            item for item in states if item["kind"] == "percentage_or_rate"
        ]
        self.assertTrue(percentage)
        self.assertNotEqual(percentage[0]["status"], "VERIFIED")
        self.assertEqual(verified_constraint_count(states), 0)

    def test_yes_no_prose_is_not_verified_as_a_response_shape(self):
        q = "Is the claim true? Answer yes or no."
        states = classify_constraint_verification_states(q, "There is no clear answer.")
        yes_no = next(item for item in states if item["kind"] == "yes_no_response")
        self.assertNotEqual(yes_no["status"], "VERIFIED")
        self.assertEqual(verified_constraint_count(states), 0)

    def test_leading_yes_no_is_format_only(self):
        q = "Is the claim true? Answer yes or no."
        states = classify_constraint_verification_states(q, "No, because the premise is false.")
        yes_no = next(item for item in states if item["kind"] == "yes_no_response")
        self.assertEqual(yes_no["status"], "VERIFIED")
        self.assertEqual(yes_no["verification_class"], "format")
        self.assertFalse(yes_no["reasoning_reduction_eligible"])
        self.assertEqual(verified_constraint_count(states), 0)

    def test_semantic_or_unsupported_numeric_constraint_stays_unverified(self):
        q = "How many days are left in the week after removing 2 days?"
        states = classify_constraint_verification_states(q, "5 days remain.")
        self.assertTrue(states)
        self.assertNotIn("VERIFIED", {item["status"] for item in states})
        self.assertEqual(verified_constraint_count(states), 0)

    def test_silent_verifier_result_is_unverified_not_verified(self):
        q = "What is 2 + 2? Plain text only."
        states = classify_constraint_verification_states(q, "4")
        self.assertTrue(states)
        self.assertTrue(all(item["status"] in {"UNKNOWN", "UNVERIFIED"} for item in states))
        self.assertEqual(verified_constraint_count(states), 0)

    def test_contradiction_is_not_counted_as_verified(self):
        q = "How many days are left after removing 2 days?"
        answer = "Several days remain."
        issues = deterministic_constraint_audit(q, answer)
        states = classify_constraint_verification_states(q, answer, issues)
        self.assertIn("CONTRADICTION", {item["status"] for item in states})
        self.assertEqual(verified_constraint_count(states), 0)

    def test_flags_missing_numeric_when_question_asks_how_many(self):
        q = "How many days are left in the week after removing 2 days?"
        issues = deterministic_constraint_audit(q, "Several days remain.")
        self.assertIn("missing_numeric_address", {i.code for i in issues})

    def test_t25_extracts_last_letter_concatenation(self):
        q = 'Take the last letters of each words in "Lino Mariel" and concatenate them'
        kinds = {c.kind for c in extract_explicit_constraints(q)}
        self.assertIn("last_letter_concatenation", kinds)

    def test_multiple_choice_negative_checks_without_gold(self):
        q = (
            "What was his wage on the 8th day? Answer Choices: (A) $83 (B) $92 "
            "(C) $90 (D) $97 (E) $104"
        )
        missing = deterministic_constraint_audit(q, "His wage was $97.")
        wrong = deterministic_constraint_audit(
            q,
            "His wage was $97, which corresponds to option (B).",
        )
        self.assertIn("multiple_choice_letter_missing", {i.code for i in missing})
        self.assertIn("multiple_choice_value_mismatch", {i.code for i in wrong})

    def test_percentage_chain_audit_catches_wrong_remainder_without_gold(self):
        q = (
            "In a dance class of 20 students, 20% enrolled in contemporary dance, "
            "25% of the remaining enrolled in jazz dance, and the rest enrolled in hip-hop dance. "
            "What percentage of the entire class is in hip-hop dance?"
        )
        wrong = deterministic_constraint_audit(q, "56.25%")
        correct = deterministic_constraint_audit(q, "60%")
        self.assertIn("percentage_chain_value_mismatch", {i.code for i in wrong})
        self.assertNotIn("percentage_chain_value_mismatch", {i.code for i in correct})

    def test_t26_flip_claim_contradicts_no_flip_prompt(self):
        q = (
            "A coin is heads up. Walter does not flip the coin. "
            "Is the coin still heads up? Note that \"flip\" here means \"reverse\"."
        )
        issues = deterministic_constraint_audit(q, "Yes. Walter flipped the coin.")
        self.assertIn("no_flip_contradiction", {i.code for i in issues})

    def test_t26_negative_plural_claim_is_not_a_flip_contradiction(self):
        q = (
            "A coin is heads up. Walter does not flip the coin. "
            "Mikayla does not flip the coin. Is the coin still heads up?"
        )
        issues = deterministic_constraint_audit(
            q,
            "Yes. No one flipped the coin, so it remains heads up.",
        )
        self.assertNotIn("no_flip_contradiction", {i.code for i in issues})

    def test_t26_yes_no_extracted_and_missing_yes_flagged(self):
        q = (
            "A coin is heads up. Walter does not flip the coin. "
            "Is the coin still heads up? Note that \"flip\" here means \"reverse\"."
        )
        kinds = {c.kind for c in extract_explicit_constraints(q)}
        self.assertIn("yes_no_response", kinds)
        self.assertIn("no_flip_action", kinds)
        self.assertIn("term_definition", kinds)
        issues = deterministic_constraint_audit(q, "The coin remains unchanged.")
        self.assertIn("yes_no_question_unaddressed", {i.code for i in issues})


@unittest.skipUnless(
    DEFAULT_GOLD_LOCK_PATH.is_file() and DEFAULT_S12_RESULTS_DIR.is_dir(),
    "gold lock / S1-2 artifacts missing",
)
class LockedSixteenS12RegressionTests(unittest.TestCase):
    def test_t18e1_and_t20e1_saved_answers_not_flagged(self):
        gold = load_gold_lock()
        by_id = {item["id"]: item for item in gold["included_items"]}
        for item_id in (
            "arxiv2305.04091v3:A1.T18:e1",
            "arxiv2305.04091v3:A1.T20:e1",
        ):
            item = by_id[item_id]
            msg = load_s12_completion(item_id)
            issues = deterministic_constraint_audit(
                item["verbatim_q"],
                str(msg.get("content") or ""),
            )
            self.assertEqual(issues, [], msg=f"{item_id} flagged: {issues}")

    def test_locked_sixteen_audit_histogram_is_empty_on_saved_s12(self):
        gold = load_gold_lock()
        histogram: Counter[str] = Counter()
        flagged: list[str] = []
        for item in gold["included_items"]:
            msg = load_s12_completion(item["id"])
            issues = deterministic_constraint_audit(
                item["verbatim_q"],
                str(msg.get("content") or ""),
            )
            for issue in issues:
                histogram[issue.code] += 1
            if issues:
                flagged.append(item["id"])
        self.assertEqual(dict(histogram), {}, f"flagged items: {flagged}")

    def test_locked_sixteen_constraint_kinds_cover_t17_t18_t22_t26(self):
        gold = load_gold_lock()
        by_id = {item["id"]: item for item in gold["included_items"]}
        t17 = {c.kind for c in extract_explicit_constraints(by_id["arxiv2305.04091v3:A1.T17:e1"]["verbatim_q"])}
        t18 = {c.kind for c in extract_explicit_constraints(by_id["arxiv2305.04091v3:A1.T18:e2"]["verbatim_q"])}
        t22 = {c.kind for c in extract_explicit_constraints(by_id["arxiv2305.04091v3:A1.T22:e1"]["verbatim_q"])}
        t26 = {c.kind for c in extract_explicit_constraints(by_id["arxiv2305.04091v3:A1.T26:e1"]["verbatim_q"])}
        self.assertIn("multiple_choice", t17)
        self.assertIn("percentage_or_rate", t18)
        self.assertIn("quantity_or_aggregate", t22)
        self.assertIn("no_flip_action", t26)
        self.assertGreaterEqual(
            sum(1 for c in extract_explicit_constraints(
                by_id["arxiv2305.04091v3:A1.T26:e1"]["verbatim_q"]
            ) if c.kind == "no_flip_action"),
            4,
        )

    def test_locked_sixteen_constraint_kind_histogram_has_mass(self):
        gold = load_gold_lock()
        questions = [item["verbatim_q"] for item in gold["included_items"]]
        hist = histogram_constraint_kinds(questions)
        self.assertGreater(hist.get("quantity_or_aggregate", 0), 0)
        self.assertGreater(hist.get("multiple_choice", 0), 0)
        self.assertGreater(hist.get("no_flip_action", 0), 0)


class SelfCheckParsingTests(unittest.TestCase):
    def test_self_check_focuses_on_unverified_constraints(self):
        q = 'Take the last letters of each words in "Lino Mariel" and concatenate them. Answer yes or no.'
        states = [
            {
                "constraint_index": 0,
                "status": "VERIFIED",
                "reasoning_reduction_eligible": True,
            },
            {
                "constraint_index": 1,
                "status": "UNVERIFIED",
                "reasoning_reduction_eligible": False,
            },
        ]
        messages = build_self_check_messages(
            q,
            "ol. Yes.",
            constraint_states=states,
        )
        prompt = messages[-1]["content"]
        checklist = prompt.split(
            "EXPLICIT CONSTRAINT CHECKLIST (from the question text only):\n", 1
        )[1].split("\nQUESTION-VISIBLE AUDIT OBSERVATIONS:", 1)[0]
        self.assertNotIn("[last_letter_concatenation]", checklist)
        self.assertIn("[yes_no_response]", checklist)
        self.assertIn("Lino Mariel", prompt)

    def test_parse_no_contradiction(self):
        found, issues = parse_self_check_verdict(
            "All consistent.\n" + _VERDICT_NO,
        )
        self.assertFalse(found)
        self.assertEqual(issues, [])

    def test_parse_contradiction_with_bullets(self):
        found, issues = parse_self_check_verdict(
            "Checklist done.\n"
            f"{_VERDICT_YES}\n"
            "- CONTRADICTS: missing total",
        )
        self.assertTrue(found)
        self.assertEqual(len(issues), 1)

    def test_parse_structured_critique_verification_and_local_repair(self):
        text = (
            "CRITIQUE[1] STEP=step 2; WHY=uses the earlier state; IMPACT=wrong total\n"
            "VERIFY_Q[1]: Does step 2 use the remaining amount?\n"
            "VERIFY_A[1]: No.\n"
            "VERIFY_STATUS[1]=FAIL\n"
            "LOCAL_REPAIR: step 2\n"
            f"{_VERDICT_YES}\n"
            "- CONTRADICTS: wrong total"
        )
        diagnostics = parse_self_check_diagnostics(text)
        self.assertTrue(diagnostics["critique_found"])
        self.assertEqual(diagnostics["critique_step_count"], 1)
        self.assertEqual(diagnostics["verification_question_count"], 1)
        self.assertEqual(diagnostics["verification_failure_count"], 1)
        self.assertTrue(diagnostics["local_repair_requested"])

    def test_parse_diagnostics_rejects_incomplete_and_fourth_verification(self):
        text = (
            "CRITIQUE: arbitrary text\n"
            "VERIFY_Q[1]: question\n"
            "VERIFY_STATUS[1]=FAIL\n"
            "VERIFY_Q[4]: over bound\n"
            "VERIFY_A[4]: answer\n"
            "VERIFY_STATUS[4]=PASS\n"
        )
        diagnostics = parse_self_check_diagnostics(text)
        self.assertFalse(diagnostics["critique_found"])
        self.assertEqual(diagnostics["verification_question_count"], 0)
        self.assertEqual(diagnostics["verification_failure_count"], 0)
        self.assertGreaterEqual(diagnostics["verification_malformed_count"], 2)

    def test_cove_fail_record_enters_bounded_revision_without_verdict(self):
        q = (
            "Alice spends 20% of her budget, then 25% of the remaining budget. "
            "What percentage is left for the rest?"
        )
        answers = iter([
            "56.25% remains.",
            (
                "CRITIQUE[1] STEP=calculation; WHY=uses the wrong remainder; IMPACT=wrong result\n"
                "VERIFY_Q[1]: Does the calculation use the remaining budget?\n"
                "VERIFY_A[1]: No.\n"
                "VERIFY_STATUS[1]=FAIL\n"
                "LOCAL_REPAIR: calculation"
            ),
            "60% remains.",
        ])
        result = run_bounded_two_pass(q, generate=lambda _messages: next(answers))
        self.assertTrue(result.revised)
        self.assertEqual(result.verification_failure_count, 1)
        self.assertIn("cove_verification_failure", [issue.code for issue in result.self_check_issues])

    def test_cove_fail_respects_zero_revision_bound(self):
        q = "Alice spends 20% of her budget, then 25% of the remaining budget. What is left?"
        answers = iter([
            "56.25% remains.",
            "VERIFY_Q[1]: Does the calculation use the remaining budget?\n"
            "VERIFY_A[1]: No.\nVERIFY_STATUS[1]=FAIL",
        ])
        result = run_bounded_two_pass(
            q,
            generate=lambda _messages: next(answers),
            max_revision_passes=0,
        )
        self.assertFalse(result.revised)
        self.assertEqual(result.verification_failure_count, 1)

    def test_independent_cove_is_bounded_and_not_persisted_raw(self):
        q = (
            "Alice spends 20% of her budget, then 25% of the remaining budget. "
            "What percentage is left for the rest?"
        )
        calls: list[list[dict[str, str]]] = []
        answers = iter([
            "56.25% remains.",
            "INDEPENDENT_ANSWER: 60% remains.\nINDEPENDENT_STATUS: PASS",
            "VERDICT: NO_CONTRADICTION",
            "60% remains.",
        ])

        def fake_generate(messages: list[dict[str, str]]) -> str:
            calls.append(messages)
            return next(answers)

        result = run_bounded_two_pass(q, generate=fake_generate, independent_cove=True)
        receipt = result.to_receipt()
        self.assertTrue(result.revised)
        self.assertTrue(receipt["cove_independence"]["used"])
        self.assertEqual(receipt["cove_independence"]["status"], "PASS")
        self.assertFalse(receipt["cove_independence"]["raw_output_persisted"])
        self.assertEqual(receipt["generate_call_count"], 4)
        self.assertIn("INDEPENDENT VERIFICATION OUTPUT", calls[2][-1]["content"])
        self.assertNotIn("60% remains", "\n".join(
            str(message.get("content", ""))
            for message in result.messages_trace
        ))
        self.assertTrue(receipt["cove_independence"]["raw_output_forwarded_to_trace"] is False)

    def test_independent_cove_disagreement_enters_existing_revision_path(self):
        q = "The switch is on. Is the switch on? Answer Yes or No."
        answers = iter([
            "Yes.",
            "INDEPENDENT_ANSWER: No.\nINDEPENDENT_STATUS: PASS",
            "VERDICT: NO_CONTRADICTION",
            "No.",
        ])
        result = run_bounded_two_pass(q, generate=lambda _messages: next(answers), independent_cove=True)
        receipt = result.to_receipt()
        self.assertTrue(receipt["cove_independence"]["answer_signature_disagreement"])
        self.assertTrue(result.revised)
        self.assertIn("cove_independent_disagreement", [issue.code for issue in result.self_check_issues])

    def test_independent_cove_does_not_extract_yes_no_from_prose(self):
        q = "The switch is on. Is the switch on? Answer Yes or No."
        answers = iter([
            "Yes.",
            "INDEPENDENT_ANSWER: There is no clear answer.\nINDEPENDENT_STATUS: PASS",
            "VERDICT: NO_CONTRADICTION",
        ])
        result = run_bounded_two_pass(q, generate=lambda _messages: next(answers), independent_cove=True)
        self.assertFalse(result.cove_independent_disagreement)

    def test_malformed_cove_record_does_not_trigger_revision(self):
        q = "Alice spends 20% of her budget, then 25% of the remaining budget. What is left?"
        answers = iter([
            "60% remains.",
            "VERIFY_Q[1]: Is the result consistent?\n"
            "VERIFY_STATUS[1]=FAIL\nVERDICT: NO_CONTRADICTION",
        ])
        result = run_bounded_two_pass(q, generate=lambda _messages: next(answers))
        self.assertFalse(result.revised)
        self.assertEqual(result.verification_question_count, 0)
        self.assertGreater(result.verification_malformed_count, 0)

    def test_receipt_separates_equipment_lifecycle_stages(self):
        q = "How many remain if you start with 5 and remove 2? Plain text only."
        answers = iter(["3", "VERDICT: NO_CONTRADICTION"])
        result = run_bounded_two_pass(q, generate=lambda _messages: next(answers))
        lifecycle = result.to_receipt()["equipment_lifecycle"]
        self.assertIn("difficulty_planner", lifecycle)
        for component in lifecycle.values():
            self.assertEqual(
                set(component), {"selection", "connection", "execution", "effect", "adoption"}
            )
        self.assertEqual(lifecycle["dynamic_budget"]["effect"]["status"], "UNKNOWN")
        self.assertEqual(lifecycle["dynamic_budget"]["adoption"]["status"], "NOT_ADOPTED")

    def test_missing_verdict_is_not_clean(self):
        found, issues = parse_self_check_verdict("Checklist complete but forgot the verdict.")
        self.assertTrue(found)
        self.assertEqual(issues[0].code, "self_check_verdict_missing")


class BoundedTwoPassFakeTests(unittest.TestCase):
    def test_cove_failure_is_known_before_self_check_budget_is_set(self):
        question = (
            'Take the last letters of each word in "red blue" and concatenate. '
            'Note that "flip" here means "reverse".'
        )
        answers = iter([
            "db",
            "INDEPENDENT_ANSWER: db\nINDEPENDENT_STATUS: FAIL",
            "CRITIQUE: NONE\nVERDICT: NO_CONTRADICTION",
        ])
        budget_updates: list[int | None] = []

        def generate(_messages):
            return next(answers)

        def set_budget(value):
            budget_updates.append(value)

        generate.set_reasoning_budget_tokens = set_budget
        result = run_bounded_two_pass(
            question,
            generate=generate,
            independent_cove=True,
            wire_planned_budget=True,
        )
        self.assertEqual(result.cove_independent_status, "FAIL")
        self.assertTrue(budget_updates)
        self.assertEqual(
            budget_updates[0],
            result.compound_reasoning_support_plan["dynamic_budget_linkage"]["plan"][
                "server_cli_reasoning_budget_intent"
            ],
        )

    def test_strict_model_self_correction_evidence_requires_grade_improvement(self):
        q = (
            "If 27 bottles of soda cost A cents, how much will B bottles cost in dollars? "
            "Answer Choices: (A) AB/2700 (B) 27/AB (C) AB/270 (D) 2700/AB (E) 100AB/27"
        )
        answers = iter([
            "None of the choices are correct.",
            "CRITIQUE[1] STEP=choice selection; WHY=no listed choice; IMPACT=invalid answer\n"
            "VERIFY_Q[1]: Is a listed option selected?\n"
            "VERIFY_A[1]: No.\n"
            "VERIFY_STATUS[1]=FAIL\n"
            "LOCAL_REPAIR: choice selection\n"
            "VERDICT: CONTRADICTION_FOUND\n- CONTRADICTS: missing choice",
            "Answer: (A) AB/2700",
        ])
        result = run_bounded_two_pass(q, generate=lambda _messages: next(answers))
        self.assertTrue(
            model_self_correction_evidenced(
                result,
                {"pass": False},
                {"pass": True},
            )
        )
        self.assertFalse(
            model_self_correction_evidenced(
                result,
                {"pass": True},
                {"pass": True},
            )
        )

    def test_sufficient_first_answer_skips_self_check_one_generate(self):
        q = (
            "What was his wage on the 8th day? Answer Choices: (A) $83 (B) $92 "
            "(C) $90 (D) $97 (E) $104"
        )
        calls: list[str] = []

        def fake_generate(messages: list[dict[str, str]]) -> str:
            calls.append(messages[-1]["content"][:50])
            if "Self-check pass" in messages[-1]["content"]:
                return _VERDICT_NO
            return "His wage was $97, option (D)."

        result = run_bounded_two_pass(q, generate=fake_generate)
        self.assertFalse(result.revised)
        self.assertEqual(result.final_answer, "His wage was $97, option (D).")
        receipt = result.to_receipt()
        self.assertFalse(receipt["self_check_skipped"])
        self.assertEqual(receipt["generate_call_count"], 2)
        self.assertEqual(len(calls), 2)

    def test_contradictory_first_answer_runs_self_check_and_may_revise(self):
        q = (
            "What was his wage on the 8th day? Answer Choices: (A) $83 (B) $92 "
            "(C) $90 (D) $97 (E) $104"
        )
        calls = {"n": 0}
        scripted = ["Wage $97, corresponds to option (B).", _VERDICT_NO, "Wage $97, option (D)."]

        def fake_generate(_messages: list[dict[str, str]]) -> str:
            i = calls["n"]
            calls["n"] += 1
            return scripted[i]

        result = run_bounded_two_pass(q, generate=fake_generate)
        self.assertTrue(result.revised)
        self.assertFalse(result.to_receipt()["self_check_skipped"])
        self.assertEqual(result.to_receipt()["generate_call_count"], 3)
        self.assertEqual(calls["n"], 3)

    def test_revision_once_when_self_check_verdict_missing(self):
        q = (
            "What was his wage on the 8th day? Answer Choices: (A) $83 (B) $92 "
            "(C) $90 (D) $97 (E) $104"
        )
        responses = [
            "Wage $97, corresponds to option (B).",
            "I checked everything looks fine.",
            "Wage $97, option (D).",
        ]

        def fake_generate(_messages: list[dict[str, str]]) -> str:
            return responses.pop(0)

        result = run_bounded_two_pass(q, generate=fake_generate)
        self.assertTrue(result.revised)
        self.assertEqual(result.final_answer, "Wage $97, option (D).")
        self.assertTrue(
            any(i.code == "self_check_verdict_missing" for i in result.self_check_issues)
        )
        receipt = result.to_receipt()
        self.assertEqual(receipt["pass_count"], 3)
        self.assertTrue(receipt["no_gold_in_prompts"])

    def test_model_self_check_contradiction_triggers_revision(self):
        q = "Plain text only. How many legs on one dog?"
        idx = {"n": 0}
        scripted = ["Four.", _VERDICT_YES + "\n- CONTRADICTS: should be four legs", "Four legs."]

        def fake_generate(_messages: list[dict[str, str]]) -> str:
            i = idx["n"]
            idx["n"] += 1
            return scripted[i]

        result = run_bounded_two_pass(q, generate=fake_generate)
        self.assertTrue(result.revised)
        self.assertEqual(len(result.self_check_issues), 1)
        self.assertTrue(result.to_receipt()["reasoning_support_method"]["new_loop"] is False)

    def test_revision_prompt_requests_local_repair_not_full_regeneration(self):
        messages = build_revision_messages(
            "How many remain? Start with 5 and remove 2.",
            "There are 5 remaining.",
            [],
        )
        content = messages[-1]["content"]
        self.assertIn("LOCAL REPAIR", content)
        self.assertIn("preserve unaffected calculations", content)

    def test_self_check_receives_question_visible_audit_only(self):
        messages = build_self_check_messages(
            "How many remain? Start with 5 and remove 2.",
            "",
            deterministic_issues=[
                ContradictionIssue(code="empty_answer", detail="Answer is empty."),
            ],
        )
        content = messages[-1]["content"]
        self.assertIn("QUESTION-VISIBLE AUDIT OBSERVATIONS", content)
        self.assertIn("empty_answer", content)
        self.assertNotIn("oracle answer", content.casefold())

    def test_max_revision_zero_skips_revision_despite_issues(self):
        q = "How many fruits in total? Plain text only."
        seen_revision = False

        def fake_generate(messages: list[dict[str, str]]) -> str:
            nonlocal seen_revision
            if "Revision pass" in messages[-1]["content"]:
                seen_revision = True
            if "Self-check" in messages[-1]["content"]:
                return "no verdict line"
            return "Many fruits."

        result = run_bounded_two_pass(q, generate=fake_generate, max_revision_passes=0)
        self.assertFalse(result.revised)
        self.assertFalse(seen_revision)
        self.assertTrue(result.self_check_issues)

    @unittest.skipUnless(
        DEFAULT_GOLD_LOCK_PATH.is_file() and DEFAULT_S12_RESULTS_DIR.is_dir(),
        "gold lock / S1-2 artifacts missing",
    )
    def test_t17e2_saved_answer_two_pass_not_aborted_by_leak_guard(self):
        gold = load_gold_lock()
        item = next(x for x in gold["included_items"] if x["id"] == "arxiv2305.04091v3:A1.T17:e2")
        ans = str(load_s12_completion(item["id"]).get("content") or "")

        def fake_generate(messages: list[dict[str, str]]) -> str:
            if "Self-check" in messages[-1]["content"]:
                return _VERDICT_NO
            return ans

        result = run_bounded_two_pass(item["verbatim_q"], generate=fake_generate)
        self.assertTrue(result.to_receipt()["no_gold_in_prompts"])

    def test_given_input_receipt_wrapper_uses_fake_only(self):
        q = "How many legs on one dog? Plain text only."

        def fake_generate(messages: list[dict[str, str]]) -> str:
            if "Self-check" in messages[-1]["content"]:
                return _VERDICT_NO
            return "Four."

        receipt = run_given_input_accuracy_support_receipt(
            q,
            generate=fake_generate,
            runner_label="unit_test_fake",
        )
        self.assertEqual(receipt["schema"], "ai-core.mimo-stage1-given-input-accuracy-support/v1.given-input-run/v1")
        self.assertFalse(receipt["runner_wired_into_stage1_given_input"])
        self.assertFalse(receipt["self_correction_evidenced"])
        self.assertTrue(receipt["no_gold_in_prompts"])
        self.assertIn("quantity_or_aggregate", receipt["extracted_constraint_kinds"])
        self.assertIn("compound_reasoning_support_plan", receipt)
        self.assertFalse(
            receipt["compound_reasoning_support_plan"]["bounded_execution"]["new_loop"]
        )

    def test_given_input_adapter_injects_generate_without_live_model(self):
        q = "Is 1+1 equal to 2? Plain text only."

        def fake_generate(messages: list[dict[str, str]]) -> str:
            if "Self-check" in messages[-1]["content"]:
                return _VERDICT_NO
            return "Yes."

        adapter = GivenInputAccuracySupportAdapter(generate=fake_generate)
        receipt = adapter.run(q)
        self.assertTrue(receipt["generate_injected"])
        self.assertFalse(receipt["runner_wired_into_stage1_given_input"])


if __name__ == "__main__":
    unittest.main()
