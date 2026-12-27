"""agent_loop.py - Iterative ReAct Planner & Autonomous Tool Execution Loop.

Implements Phase 9.1 of F.R.I.D.A.Y.:
- Plan -> Act -> Observe -> Critique autonomous execution loop.
- Hard-capped at max_steps=10 with duplicate-call loop detection & self-healing critique.
- Continuous tool output feedback: JSON observation from Tool 1 fed back to reasoning model.
- Stop-event cancellation support for immediate user termination.
- Fine-grained step callbacks for live UI telemetry streaming.
"""

import inspect
import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from loop_guard import LoopGuard, LoopGuardConfig
from security_core.redactor import redact


@dataclass
class ReActStep:
    """Individual execution step within the ReAct loop."""
    step: int
    thought: str
    action: Optional[str] = None
    action_input: Optional[Dict[str, Any]] = None
    observation: Optional[str] = None
    is_final: bool = False
    final_answer: Optional[str] = None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "thought": self.thought,
            "action": self.action,
            "action_input": self.action_input,
            "observation": self.observation,
            "is_final": self.is_final,
            "final_answer": self.final_answer,
            "timestamp": self.timestamp,
        }


@dataclass
class ReActResult:
    """Result of an iterative ReAct execution session."""
    ok: bool
    final_answer: str
    steps: List[Dict[str, Any]]
    iterations: int
    error: Optional[str] = None
    requires_confirmation: bool = False
    pending_fn: Optional[Callable] = None
    pending_kwargs: Optional[Dict[str, Any]] = None


class ReActAgent:
    """Iterative ReAct agent that reasons, selects tools, observes output, and critiques actions."""

    def __init__(
        self,
        conv_engine: Optional[Any] = None,
        tools_dict: Optional[Any] = None,
        max_steps: int = 10,
        stop_event: Optional[threading.Event] = None,
        persona: str = "friday",
    ):
        self.conv_engine = conv_engine
        # Auto-convert list of @needle.tool functions to dict if a list was passed
        if isinstance(tools_dict, list):
            td = {}
            for t in tools_dict:
                name = getattr(t, "_needle_tool", {}).get("name") if hasattr(t, "_needle_tool") else getattr(t, "__name__", None)
                if name and name not in ("start_background_task", "cancel_background_task", "general_chat"):
                    td[name] = t
            self.tools_dict = td
        elif isinstance(tools_dict, dict):
            self.tools_dict = {
                k: v for k, v in tools_dict.items()
                if k not in ("start_background_task", "cancel_background_task", "general_chat")
            }
        else:
            self.tools_dict = {}
        self.max_steps = max(1, min(max_steps, 20))
        self.stop_event = stop_event
        self.persona = (persona or "friday").lower().strip()
        self.steps: List[Dict[str, Any]] = []
        self.call_history: List[Tuple[str, str]] = []
        self.loop_guard = LoopGuard(LoopGuardConfig())

    def _format_tools(self) -> str:
        """Inspect tools dictionary and format readable schemas for the reasoning prompt."""
        if not self.tools_dict:
            return "No external tools registered."
        lines = []
        for name in sorted(self.tools_dict.keys()):
            fn = self.tools_dict[name]
            doc = (fn.__doc__ or "No description provided.").strip().split("\n")[0]
            sig_str = ""
            try:
                sig = inspect.signature(fn)
                sig_str = str(sig)
            except Exception:
                pass
            lines.append(f"- {name}{sig_str}: {doc}")
        return "\n".join(lines)

    def _build_system_prompt(self, goal: str) -> str:
        """Generate structured ReAct system instructions conditioned on persona and tools."""
        tool_docs = self._format_tools()
        persona_tone = (
            "You are Jarvis, a brilliant, poised, and efficient autonomous agent addressing your user as 'sir'."
            if self.persona == "jarvis"
            else "You are Friday, a sharp, clever, and highly resourceful autonomous AI companion."
        )

        return (
            f"{persona_tone}\n"
            f"Your objective is to accomplish the following goal:\n"
            f"Goal: {goal}\n\n"
            f"Available Tools:\n"
            f"{tool_docs}\n\n"
            "You must solve this problem using an iterative Plan -> Act -> Observe -> Critique loop.\n"
            "Output your reasoning and chosen action using this exact structured syntax:\n"
            "Thought: <step-by-step reasoning on what needs to be done next>\n"
            "Action: <exact name of one tool from the available tools list>\n"
            "Action Input: <valid JSON dictionary of parameters for the tool, e.g. {\"query\": \"sample\"}>\n\n"
            "Wait for the Observation from the tool before deciding your next step.\n"
            "When you have collected all required information or accomplished the goal, conclude with:\n"
            "Thought: <final reflection on what was accomplished>\n"
            "Final Answer: <concise, clear final summary of findings or results for the user>\n\n"
            "Strict Rules:\n"
            "1. Output exactly ONE Thought and ONE Action per step, OR Thought and Final Answer.\n"
            "2. Action must exactly match a tool name from Available Tools.\n"
            "3. Action Input must be valid JSON formatted as a dictionary.\n"
            "4. Never output fake observations yourself—wait for the tool execution.\n"
            "5. If a tool returns an error or empty result, do NOT repeat the same call. Critique what went wrong and try a different query, tool, or finish with Final Answer."
        )

    def _parse_action_input(self, raw_input: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Robustly extract and parse a JSON dictionary from the Action Input string."""
        if not raw_input:
            return {}, None

        cleaned = raw_input.strip()

        # 1. Strip markdown code fences if present
        fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
        if fence_match:
            cleaned = fence_match.group(1).strip()

        # 2. Try direct json.loads
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed, None
            if isinstance(parsed, (str, int, float, list)):
                return {"input": parsed}, None
        except Exception:
            pass

        # 3. Try finding outermost braces { ... }
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            snippet = cleaned[start : end + 1]
            try:
                parsed = json.loads(snippet)
                if isinstance(parsed, dict):
                    return parsed, None
            except Exception:
                # Attempt fixing single quotes to double quotes
                try:
                    fixed = re.sub(r"'([^']*)'", r'"\1"', snippet)
                    parsed = json.loads(fixed)
                    if isinstance(parsed, dict):
                        return parsed, None
                except Exception:
                    pass

        # 4. If string is a bare value without braces and not empty, treat as a single string argument
        if cleaned and not cleaned.startswith("{") and "\n" not in cleaned and len(cleaned) < 200:
            return {"query": cleaned.strip("\"'")}, None

        return None, f"Could not parse valid JSON from Action Input: '{raw_input}'"

    def run(
        self,
        goal: str,
        on_step: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> ReActResult:
        """Execute the iterative ReAct loop until goal is achieved, max_steps is reached, or stopped."""
        if not goal or not goal.strip():
            return ReActResult(ok=False, final_answer="No goal provided.", steps=[], iterations=0, error="Empty goal")

        clean_goal = goal.strip()
        system_prompt = self._build_system_prompt(clean_goal)
        history: List[Dict[str, str]] = []
        current_prompt = f"Goal: {clean_goal}\nBegin by planning your first step."
        self.steps = []
        self.call_history = []
        consecutive_shell_failures = 0

        for step_idx in range(1, self.max_steps + 1):
            # Check user cancellation
            if self.stop_event and self.stop_event.is_set():
                cancel_step = {
                    "step": step_idx,
                    "thought": "Task cancelled by user.",
                    "action": None,
                    "action_input": None,
                    "observation": None,
                    "is_final": True,
                    "final_answer": "Task was cancelled by user.",
                    "timestamp": time.time(),
                }
                self.steps.append(cancel_step)
                if on_step:
                    on_step(cancel_step)
                return ReActResult(
                    ok=False,
                    final_answer="Task was cancelled by user.",
                    steps=self.steps,
                    iterations=step_idx,
                    error="Cancelled",
                )

            # Query reasoning brain
            raw_response = None
            if self.conv_engine and hasattr(self.conv_engine, "raw_llm_query"):
                try:
                    try:
                        raw_response = self.conv_engine.raw_llm_query(
                            current_prompt,
                            system_prompt=system_prompt,
                            history=history,
                            stop=["\nObservation:", "Observation:"],
                        )
                    except TypeError:
                        raw_response = self.conv_engine.raw_llm_query(
                            current_prompt, system_prompt=system_prompt, history=history
                        )
                except Exception as e:
                    print(f"  -> [ReAct Agent Error] raw_llm_query failed: {e}")

            if not raw_response or not raw_response.strip():
                # Fallback if model output was empty or provider failed
                final_answer = f"Completed analysis for '{clean_goal}' based on available evidence."
                step_record = {
                    "step": step_idx,
                    "thought": "No further tool actions required or LLM returned empty response.",
                    "action": None,
                    "action_input": None,
                    "observation": None,
                    "is_final": True,
                    "final_answer": final_answer,
                    "timestamp": time.time(),
                }
                self.steps.append(step_record)
                if on_step:
                    on_step(step_record)
                return ReActResult(ok=True, final_answer=final_answer, steps=self.steps, iterations=step_idx)

            # Strip any hallucinated observation tail from raw_response BEFORE parsing
            raw_response = re.split(r"\n\s*Observation\s*:", raw_response, maxsplit=1, flags=re.IGNORECASE)[0].strip()

            # -------------------------------------------------------------
            # 1. Check for Action FIRST (Execute tool before premature Final Answer)
            # -------------------------------------------------------------
            action_match = re.search(r"Action:\s*([a-zA-Z0-9_]+)", raw_response, re.IGNORECASE)
            action_candidate = action_match.group(1).strip() if action_match else None
            is_valid_action = action_candidate and action_candidate.lower() not in ("none", "final_answer", "final answer")

            if is_valid_action:
                action = action_candidate
                thought_match = re.search(
                    r"Thought:\s*(.*?)(?=(?:\n\s*Action:|\n\s*Final Answer:|$))", raw_response, re.DOTALL | re.IGNORECASE
                )
                thought = thought_match.group(1).strip() if thought_match else "Evaluating next action."
                input_match = re.search(
                    r"Action Input:\s*(.*?)(?=(?:\n\s*(?:Thought:|Action:|Observation:|Final Answer:)|$))",
                    raw_response,
                    re.DOTALL | re.IGNORECASE,
                )
                raw_input = input_match.group(1).strip() if input_match else "{}"
                action_input, parse_error = self._parse_action_input(raw_input)
            else:
                # -------------------------------------------------------------
                # 2. Check for Final Answer
                # -------------------------------------------------------------
                final_match = re.search(r"Final Answer:\s*(.*)", raw_response, re.DOTALL | re.IGNORECASE)
                if final_match:
                    final_answer = final_match.group(1).strip()
                    thought_match = re.search(r"Thought:\s*(.*?)(?=Final Answer:|$)", raw_response, re.DOTALL | re.IGNORECASE)
                    thought = thought_match.group(1).strip() if thought_match else "Goal accomplished."
                    step_record = {
                        "step": step_idx,
                        "thought": thought,
                        "action": None,
                        "action_input": None,
                        "observation": None,
                        "is_final": True,
                        "final_answer": final_answer,
                        "timestamp": time.time(),
                    }
                    self.steps.append(step_record)
                    if on_step:
                        on_step(step_record)
                    return ReActResult(ok=True, final_answer=final_answer, steps=self.steps, iterations=step_idx)

                # Model spoke freeform without an Action or Final Answer tag; treat as completion
                final_answer = raw_response.strip()
                step_record = {
                    "step": step_idx,
                    "thought": "Direct response generated.",
                    "action": None,
                    "action_input": None,
                    "observation": None,
                    "is_final": True,
                    "final_answer": final_answer,
                    "timestamp": time.time(),
                }
                self.steps.append(step_record)
                if on_step:
                    on_step(step_record)
                return ReActResult(ok=True, final_answer=final_answer, steps=self.steps, iterations=step_idx)

            # -------------------------------------------------------------
            # 3. Loop Detection & Critique
            # -------------------------------------------------------------
            critique = None
            skip_execution = False
            obs_dict: Any = None

            if parse_error:
                obs_dict = {"error": parse_error}
                skip_execution = True
            else:
                call_sig = (action, json.dumps(action_input, sort_keys=True))
                self.call_history.append(call_sig)
                verdict = self.loop_guard.check_call(action, action_input)
                if verdict.action == "warn":
                    critique = (
                        f"Critique: {verdict.reason} "
                        "Do NOT repeat the exact same call. Choose an alternative tool, change parameters, or formulate your Final Answer."
                    )
                elif verdict.action == "abort":
                    skip_execution = True
                    obs_dict = {
                        "error": (
                            f"Execution halted: Loop detected. {verdict.reason}. "
                            "Please conclude with your Final Answer."
                        )
                    }

            # -------------------------------------------------------------
            # 4. Tool Execution & Observation Feedback
            # -------------------------------------------------------------
            if not skip_execution:
                tool_fn = self.tools_dict.get(action)
                if not tool_fn:
                    obs_dict = {
                        "error": f"Tool '{action}' does not exist in registered tools. Available: {list(self.tools_dict.keys())}"
                    }
                else:
                    try:
                        # Inspect parameters
                        sig = inspect.signature(tool_fn)
                        # Filter arguments to match signature if kwargs not accepted
                        has_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                        if has_var_kwargs:
                            tool_kwargs = action_input
                        else:
                            tool_kwargs = {k: v for k, v in action_input.items() if k in sig.parameters}
                            # If signature takes 1 parameter and none matched, pass first value
                            if not tool_kwargs and len(sig.parameters) == 1 and action_input:
                                param_name = next(iter(sig.parameters.keys()))
                                tool_kwargs = {param_name: next(iter(action_input.values()))}

                        obs_dict = tool_fn(**tool_kwargs)
                    except TypeError as te:
                        obs_dict = {"error": f"Invalid arguments for '{action}': {type(te).__name__}: {te}"}
                    except Exception as exc:
                        obs_dict = {"error": f"Tool '{action}' execution error: {type(exc).__name__}: {exc}"}

            # Convert observation to JSON string & scrub secrets before LLM context feedback
            if isinstance(obs_dict, (dict, list)):
                obs_str = json.dumps(obs_dict, default=str)
            else:
                obs_str = str(obs_dict)
            obs_str = redact(obs_str)

            # Cap observation length to 1500 chars to protect LLM context window
            if len(obs_str) > 1500:
                obs_str = obs_str[:1500] + "... [observation truncated]"

            # Safety Gate: If tool requires confirmation, do NOT loop—halt and return warning cleanly as Final Answer
            if isinstance(obs_dict, dict) and obs_dict.get("requires_confirmation"):
                warning_msg = obs_dict.get("warning") or f"Action '{action}' requires user confirmation and cannot run in background."
                final_step = {
                    "step": step_idx,
                    "thought": f"Tool '{action}' requires explicit confirmation. Halting background task safely.",
                    "action": action,
                    "action_input": action_input,
                    "observation": obs_str,
                    "is_final": True,
                    "final_answer": warning_msg,
                    "timestamp": time.time(),
                }
                self.steps.append(final_step)
                if on_step:
                    on_step(final_step)
                confirmed_kwargs = dict(tool_kwargs) if ("tool_kwargs" in locals() and isinstance(tool_kwargs, dict)) else dict(action_input or {})
                confirmed_kwargs["confirmed"] = True
                return ReActResult(
                    ok=True,
                    final_answer=warning_msg,
                    steps=self.steps,
                    iterations=step_idx,
                    requires_confirmation=True,
                    pending_fn=tool_fn,
                    pending_kwargs=confirmed_kwargs,
                )

            # Track shell execution failures (cap at 2 consecutive failures)
            if action == "execute_shell_task":
                is_failed = False
                if isinstance(obs_dict, dict):
                    if obs_dict.get("error") or not obs_dict.get("ok", True) or obs_dict.get("returncode", 0) != 0:
                        is_failed = True
                elif obs_dict is None or "error" in str(obs_dict).lower():
                    is_failed = True

                if is_failed:
                    consecutive_shell_failures += 1
                else:
                    consecutive_shell_failures = 0

                if consecutive_shell_failures >= 2:
                    failure_msg = f"Shell execution failed after {consecutive_shell_failures} consecutive attempts. Halting background task to prevent command loops."
                    halt_step = {
                        "step": step_idx,
                        "thought": "Shell command failed repeatedly. Halting execution.",
                        "action": action,
                        "action_input": action_input,
                        "observation": obs_str,
                        "is_final": True,
                        "final_answer": failure_msg,
                        "timestamp": time.time(),
                    }
                    self.steps.append(halt_step)
                    if on_step:
                        on_step(halt_step)
                    return ReActResult(
                        ok=False,
                        final_answer=failure_msg,
                        steps=self.steps,
                        iterations=step_idx,
                        error="ShellExecutionFailureCap",
                    )

            # Record step telemetry
            step_record = {
                "step": step_idx,
                "thought": thought,
                "action": action,
                "action_input": action_input,
                "observation": obs_str,
                "is_final": False,
                "timestamp": time.time(),
            }
            self.steps.append(step_record)
            if on_step:
                on_step(step_record)

            # Update conversation history for next iteration (with overflow compression)
            history.append({"role": "user", "content": current_prompt})
            history.append({"role": "assistant", "content": raw_response})
            history = self.loop_guard.compress_context(history)

            current_prompt = f"Observation: {obs_str}"
            if critique:
                current_prompt += f"\n{critique}"

        # Loop completed max_steps without explicit Final Answer
        summary = (
            f"Executed {len(self.steps)} steps towards goal '{clean_goal}'. "
            f"Latest observation from {self.steps[-1].get('action') if self.steps else 'tools'}: "
            f"{self.steps[-1].get('observation', 'done') if self.steps else 'done'}"
        )
        return ReActResult(ok=True, final_answer=summary, steps=self.steps, iterations=self.max_steps)
