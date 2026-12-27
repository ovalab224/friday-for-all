"""skills/agent_skill.py - Background Agent Task Initiation & Control.

Exposes Needle tools for launching, monitoring, and cancelling asynchronous
multi-step ReAct agent workflows.
"""

from typing import Optional
import needle
from task_manager import get_task_manager


@needle.tool
def start_background_task(goal: str, persona: str = "friday") -> dict:
    """Spawn an autonomous ReAct background agent to plan and execute a multi-step task asynchronously without blocking voice conversation.
    
    Args:
        goal: The objective or task to accomplish (e.g. 'find all pdfs and summarize them').
        persona: The active persona executing the task ('jarvis' or 'friday').
    """
    mgr = get_task_manager()
    task = mgr.submit_task(goal=goal, persona=persona)
    return {
        "ok": True,
        "task_id": task.task_id,
        "status": "QUEUED",
        "goal": goal,
        "summary": f"Background task #{task.task_id} spawned for '{goal}'.",
        "message": "Spinning up a background agent to handle that.",
    }


@needle.tool
def cancel_background_task(task_id: str) -> dict:
    """Cancel an active or running background agent task.
    
    Args:
        task_id: The ID of the task to terminate (e.g. 'task_1234abcd').
    """
    mgr = get_task_manager()
    success = mgr.cancel_task(task_id)
    return {
        "ok": success,
        "task_id": task_id,
        "status": "CANCELLED" if success else "NOT_FOUND",
        "summary": f"Background task #{task_id} has been cancelled." if success else f"Could not find background task #{task_id}.",
    }


@needle.tool
def get_background_task_status(task_id: Optional[str] = None) -> dict:
    """Check the status, steps, and progress of running or completed background agent tasks.
    
    Args:
        task_id: Optional specific task ID. If omitted, returns all tracked tasks.
    """
    mgr = get_task_manager()
    if task_id:
        t = mgr.get_task(task_id)
        if t:
            return {"ok": True, "task": t.to_dict(), "summary": f"Task #{task_id} is currently {t.status}."}
        return {"ok": False, "summary": f"Task #{task_id} was not found."}
    tasks = mgr.list_tasks()
    return {"ok": True, "tasks": [t.to_dict() for t in tasks], "summary": f"Currently tracking {len(tasks)} background task(s)."}
