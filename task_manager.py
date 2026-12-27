"""task_manager.py - Non-Blocking Background Task Manager & Agent Swarm.

Implements Phase 9.2 of F.R.I.D.A.Y.:
- Hierarchical orchestration pattern: Parent Reflex Agent (Voice/UI) delegates multi-step
  goals to background workers without blocking live conversational voice.
- Background job ticketing with statuses: QUEUED, RUNNING, WAITING_APPROVAL, COMPLETED, FAILED, CANCELLED.
- Thread-safe thread pool (ThreadPoolExecutor max_workers=3).
- Instant parent acknowledgment: "On it, sir. Spinning up a background agent to handle that."
- Proactive event dispatch for UI WebSocket streaming and TTS announcements.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import uuid

from agent_loop import ReActAgent, ReActResult


class TaskStatus:
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    WAITING_APPROVAL = "WAITING_APPROVAL"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass
class Task:
    """Represents an autonomous background agent job ticket."""
    task_id: str
    goal: str
    persona: str = "friday"
    status: str = TaskStatus.QUEUED
    steps: List[Dict[str, Any]] = field(default_factory=list)
    result: Optional[str] = None
    error: Optional[str] = None
    pending_fn: Optional[Callable] = None
    pending_kwargs: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None
    stop_event: threading.Event = field(default_factory=threading.Event)

    def to_dict(self) -> Dict[str, Any]:
        """Convert task to a clean JSON-serializable dictionary."""
        return {
            "task_id": self.task_id,
            "goal": self.goal,
            "persona": self.persona,
            "status": self.status,
            "steps_count": len(self.steps),
            "steps": self.steps,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "completed_at": self.completed_at,
        }


def normalize_tools_dict(tools: Optional[Any]) -> Dict[str, Callable]:
    """Normalize a list of @needle.tool functions or dict into a clean dict excluding recursive tools."""
    if not tools:
        return {}
    if isinstance(tools, list):
        td = {}
        for t in tools:
            name = getattr(t, "_needle_tool", {}).get("name") if hasattr(t, "_needle_tool") else getattr(t, "__name__", None)
            if name and name not in ("start_background_task", "cancel_background_task", "general_chat"):
                td[name] = t
        return td
    elif isinstance(tools, dict):
        return {
            k: v for k, v in tools.items()
            if k not in ("start_background_task", "cancel_background_task", "general_chat")
        }
    return {}


class TaskManager:
    """Manages asynchronous background agent execution and notification streaming."""

    def __init__(
        self,
        max_workers: int = 3,
        default_conv_engine: Optional[Any] = None,
        default_tools: Optional[Any] = None,
    ):
        self.max_workers = max_workers
        self.default_conv_engine = default_conv_engine
        self.default_tools = normalize_tools_dict(default_tools)
        self.executor = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="AgentSwarmWorker")
        self.tasks: Dict[str, Task] = {}
        self._lock = threading.Lock()
        self.subscribers: List[Callable[[Dict[str, Any]], None]] = []
        self.completion_callbacks: List[Callable[[Task], None]] = []

    def submit_task(
        self,
        goal: str,
        persona: str = "friday",
        conv_engine: Optional[Any] = None,
        tools_dict: Optional[Any] = None,
    ) -> Task:
        """Spawn a multi-step request into a background agent ticket and execute asynchronously."""
        task_id = f"task_{uuid.uuid4().hex[:8]}"
        task = Task(
            task_id=task_id,
            goal=goal.strip(),
            persona=(persona or "friday").lower().strip(),
            status=TaskStatus.QUEUED,
        )

        with self._lock:
            self.tasks[task_id] = task

        self._notify_subscribers({"event": "task_queued", "task": task.to_dict()})

        # Resolve tools dict safely
        tools_to_run = normalize_tools_dict(tools_dict) if tools_dict is not None else self.default_tools

        # Submit to worker pool (re-instantiate executor if previously shut down)
        if getattr(self.executor, "_shutdown", False):
            self.executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=self.max_workers, thread_name_prefix="bg_agent_task_"
            )

        self.executor.submit(
            self._run_task_worker,
            task,
            conv_engine or self.default_conv_engine,
            tools_to_run,
        )

        return task

    def _run_task_worker(
        self,
        task: Task,
        conv_engine: Optional[Any],
        tools_dict: Optional[Dict[str, Callable]],
    ) -> None:
        """Internal worker function running ReActAgent in thread pool."""
        has_com = False
        try:
            import comtypes
            comtypes.CoInitialize()
            has_com = True
        except (ImportError, Exception):
            pass

        try:
            with self._lock:
                task.status = TaskStatus.RUNNING
                task.updated_at = time.time()

            self._notify_subscribers({"event": "task_started", "task": task.to_dict()})

            # Step callback for streaming telemetry
            def on_step(step_info: Dict[str, Any]):
                with self._lock:
                    task.steps.append(step_info)
                    task.updated_at = time.time()
                self._notify_subscribers({
                    "event": "step_executed",
                    "step": step_info,
                    "task": task.to_dict(),
                })

            agent = ReActAgent(
                conv_engine=conv_engine,
                tools_dict=tools_dict,
                stop_event=task.stop_event,
                persona=task.persona,
            )

            try:
                result: ReActResult = agent.run(task.goal, on_step=on_step)
                with self._lock:
                    if task.stop_event.is_set():
                        task.status = TaskStatus.CANCELLED
                        task.error = "Task was cancelled by user"
                    elif getattr(result, "requires_confirmation", False):
                        task.status = TaskStatus.WAITING_APPROVAL
                        task.result = result.final_answer
                        task.pending_fn = getattr(result, "pending_fn", None)
                        task.pending_kwargs = dict(getattr(result, "pending_kwargs", {}) or {})
                        try:
                            from confirmation_manager import get_confirmation_manager
                            get_confirmation_manager().set_pending(
                                fn=result.pending_fn,
                                kwargs=result.pending_kwargs or {},
                                description=task.goal,
                                persona=task.persona,
                                ttl=20.0,
                            )
                        except Exception as conf_err:
                            print(f"  -> [TaskManager Pending Confirmation Warning] {conf_err}")
                    elif result.ok:
                        task.status = TaskStatus.COMPLETED
                        task.result = result.final_answer
                    else:
                        task.status = TaskStatus.FAILED
                        task.error = result.error or "Goal could not be completed"
                    task.completed_at = time.time()
                    task.updated_at = time.time()
            except Exception as e:
                with self._lock:
                    task.status = TaskStatus.FAILED
                    task.error = str(e)
                    task.completed_at = time.time()
                    task.updated_at = time.time()

            self._notify_subscribers({"event": "task_completed", "task": task.to_dict()})

            # Fire completion callbacks (e.g. for proactive voice delivery)
            for cb in list(self.completion_callbacks):
                try:
                    cb(task)
                except Exception as cb_err:
                    print(f"  -> [TaskManager Callback Warning] {cb_err}")
        finally:
            if has_com:
                try:
                    import comtypes
                    comtypes.CoUninitialize()
                except Exception:
                    pass

    def approve_task(self, task_id: str) -> Dict[str, Any]:
        """Approve and execute the pending tool for a WAITING_APPROVAL task, marking it COMPLETED or FAILED."""
        with self._lock:
            task = self.tasks.get(task_id)
            if not task:
                return {"ok": False, "error": f"Task '{task_id}' not found"}
            if task.status != TaskStatus.WAITING_APPROVAL:
                return {"ok": False, "error": f"Task '{task_id}' is not waiting for approval (current status: {task.status})"}
            pending_fn = task.pending_fn
            pending_kwargs = dict(task.pending_kwargs or {})

        if not pending_fn:
            with self._lock:
                task.status = TaskStatus.FAILED
                task.error = "No pending function registered for approval"
                task.completed_at = time.time()
                task.updated_at = time.time()
            return {"ok": False, "error": "No pending function registered"}

        try:
            kw = dict(pending_kwargs or {})
            kw["confirmed"] = True
            tool_res = pending_fn(**kw)
            res_str = str(tool_res)
            with self._lock:
                task.status = TaskStatus.COMPLETED
                task.result = res_str
                task.completed_at = time.time()
                task.updated_at = time.time()
            self._notify_subscribers({"event": "task_completed", "task": task.to_dict()})
            return tool_res if isinstance(tool_res, dict) else {"ok": True, "result": tool_res}
        except Exception as e:
            err_str = str(e)
            with self._lock:
                task.status = TaskStatus.FAILED
                task.error = err_str
                task.completed_at = time.time()
                task.updated_at = time.time()
            self._notify_subscribers({"event": "task_completed", "task": task.to_dict()})
            return {"ok": False, "error": err_str}

    def cancel_task(self, task_id: str) -> bool:
        """Signal a running task to cancel immediately."""
        with self._lock:
            task = self.tasks.get(task_id)
            if not task:
                return False

            if task.status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED):
                return False

            task.stop_event.set()
            task.status = TaskStatus.CANCELLED
            task.updated_at = time.time()
            task.completed_at = time.time()
            task_dict = task.to_dict()

        self._notify_subscribers({"event": "task_cancelled", "task": task_dict})
        return True

    def get_task(self, task_id: str) -> Optional[Task]:
        """Look up a task by its unique ID."""
        with self._lock:
            return self.tasks.get(task_id)

    def list_tasks(self, status: Optional[str] = None) -> List[Task]:
        """Return all tasks, optionally filtered by status."""
        with self._lock:
            if status:
                return [t for t in self.tasks.values() if t.status.upper() == status.upper()]
            return list(self.tasks.values())

    def clear_completed_tasks(self) -> int:
        """Remove finished tasks from the active in-memory tracker."""
        with self._lock:
            to_remove = [
                tid
                for tid, t in self.tasks.items()
                if t.status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED)
            ]
            for tid in to_remove:
                del self.tasks[tid]
            return len(to_remove)

    def subscribe(self, callback: Callable[[Dict[str, Any]], None]) -> Callable[[], None]:
        """Register a subscriber callback for task telemetry updates. Returns an un-subscribe function."""
        with self._lock:
            self.subscribers.append(callback)

        def unsubscribe():
            with self._lock:
                if callback in self.subscribers:
                    self.subscribers.remove(callback)

        return unsubscribe

    def add_completion_callback(self, callback: Callable[[Task], None]) -> None:
        """Register a callback invoked when any task reaches a terminal state."""
        with self._lock:
            self.completion_callbacks.append(callback)

    def _notify_subscribers(self, payload: Dict[str, Any]) -> None:
        """Broadcast payload to all subscribed listeners."""
        with self._lock:
            subs = list(self.subscribers)
        for s in subs:
            try:
                s(payload)
            except Exception as e:
                print(f"  -> [TaskManager Subscriber Warning] {e}")

    def shutdown(self, wait: bool = False) -> None:
        """Cancel running tasks and shut down thread pool."""
        with self._lock:
            for task in self.tasks.values():
                if task.status == TaskStatus.RUNNING:
                    task.stop_event.set()
                    task.status = TaskStatus.CANCELLED
        self.executor.shutdown(wait=wait)


# Global singleton instance
_task_manager_instance: Optional[TaskManager] = None
_task_manager_lock = threading.Lock()


def get_task_manager() -> TaskManager:
    """Return the global TaskManager singleton."""
    global _task_manager_instance
    with _task_manager_lock:
        if _task_manager_instance is None or getattr(_task_manager_instance.executor, "_shutdown", False):
            _task_manager_instance = TaskManager()
        return _task_manager_instance


def set_task_manager(mgr: TaskManager) -> None:
    """Override or reset the global TaskManager instance (primarily for testing)."""
    global _task_manager_instance
    with _task_manager_lock:
        _task_manager_instance = mgr
