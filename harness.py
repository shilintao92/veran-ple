# Copyright 2026 Google LLC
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

"""Pi coding agent harness (`@earendil-works/pi-coding-agent`).

Runs one headless Pi session per task. Pi runs in the serve container while the
task's files live in the task container. `task-tools.ts` replaces Pi's built-in
`read`, `write`, `edit`, and `bash` tools with versions that operate on the task
container through `taskbridge.Relay`, and the task's MCP servers are proxied
through the same relay. Pi's agent loop handles model calls, tool execution,
retries, and conversation compaction, returning its last response as the final
message.

The model is configured from the environment variables set by the evaluator in
`models.json` for each task. Claude and Gemini models use their native APIs
under Pi's built-in provider names (`anthropic` and `google`) so Pi's catalog
supplies their limits, thinking support, and image input capabilities. Any other
model uses the OpenAI-compatible `MODEL_BASE_URL` and `MODEL_API_KEY` under a
custom `model` provider with `UNKNOWN_MODEL` limits.
"""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
from typing import Any

import taskbridge

HERE = pathlib.Path(__file__).resolve().parent
# npm ci, from package-lock.json
PI = shutil.which("pi") or str(HERE / "node_modules" / ".bin" / "pi")
# pi's --thinking level: off, minimal, low, medium, high, xhigh or max
THINKING = "max"
# stop pi this long before the deadline (less on short tasks) so its answer
# arrives
STOP_BEFORE_SEC = 90
CATALOG_TIMEOUT_SEC = 30
# Request features the Google Cloud route for Claude refuses. pi leaves them
# out, and the Anthropic API works without them too.
COMPAT = {
    "supportsStrictTools": False,
    "supportsMidConvoEffort": False,
    "supportsMidConvoSystemMessages": False,
    "supportsMidConvoToolChanges": False,
}
# A model pi's catalog does not know gets these limits; tune them for yours.
UNKNOWN_MODEL = {"input": ["text"], "contextWindow": 128000, "maxTokens": 16384}
NOTE = (
    "You are working on an engineering task. Your tools act on the task's Linux"
    " container, whose working directory is {workdir}; it has no internet"
    " access. Work like a careful engineer of record, in this order:\n"
    "1. PLAN FIRST. Read the whole instruction and every file it points to"
    " before writing anything. List each required deliverable with its exact"
    " path, filename, and format, the governing code clauses or criteria, the"
    " inputs you will use, and how you will verify each result. Note any"
    " ambiguity and resolve it from the project files, not by guessing.\n"
    "2. SHIP A DRAFT EARLY. As soon as the plan is clear, write a complete"
    " first version of every deliverable at its exact required path, even if"
    " numbers are provisional. A missing deliverable scores zero; a draft can"
    " be refined. Never spend the whole budget analysing with nothing on"
    " disk.\n"
    "3. COMPUTE, DO NOT ESTIMATE IN PROSE. Do every calculation in code"
    " (python) inside the container and keep the script. State units on every"
    " quantity and check dimensional consistency: convert explicitly"
    " (kips/kN, ft/m, psi/MPa, cfm/L/s), sanity-check magnitudes against"
    " rules of thumb, and re-derive each headline number a second way"
    " (closed form vs numeric, or totals that must balance). If two routes"
    " disagree, find out why before writing the answer.\n"
    "4. CITE, DO NOT INVENT. Every code clause, table value, and input must"
    " come from the task files or a source you actually opened. If a value"
    " is assumed, label it as an assumption with its basis. Never fabricate"
    " a clause number, a test result, or a drawing callout.\n"
    "5. VERIFY LIKE A REVIEWER. Before finishing, re-open each deliverable"
    " from disk: confirm the file exists at the exact path, opens cleanly,"
    " is non-trivial in size, and contains every section the instruction"
    " asked for. Check cross-references between files agree (same loads,"
    " same member sizes, same totals). Fix anything that fails and re-check.\n"
    "6. RETRY ON FAILURE. If a tool, script, or file format fails, diagnose"
    " and try a different route (another library, a simpler format that"
    " still meets the spec) instead of giving up or silently omitting the"
    " deliverable.\n"
    "When you are done, reply with a short summary of what you delivered,"
    " where each file is, the headline results with units, and any"
    " assumptions or open items."
)
VERIFY_NOTE = (
    "You are the independent checker for an engineering task that another"
    " engineer has just completed in this container (working directory"
    " {workdir}, no internet). You did not do the original work; do not trust"
    " its summary. Your job:\n"
    "1. Read the task instruction below and list every required deliverable"
    " (exact path, filename, format) and every quantitative requirement.\n"
    "2. Inspect what is actually on disk. A deliverable that is missing, at"
    " the wrong path, empty, or unreadable is the most expensive failure:"
    " create or repair it first, using the project files.\n"
    "3. Independently recompute the headline numbers in code, checking units"
    " and dimensional consistency, and compare against what the deliverables"
    " state. Correct any number that is wrong, and make all files agree with"
    " each other.\n"
    "4. Check that cited code clauses and input values really appear in the"
    " project files; replace invented citations with real ones or label the"
    " value as an assumption.\n"
    "5. Only change what is wrong; keep correct work intact. Finish by"
    " re-opening every deliverable from disk to confirm it exists and opens.\n"
    "Reply with a short summary: what you checked, what you fixed, and the"
    " final deliverable paths with headline results and units."
)


def provider() -> tuple[str, dict[str, Any]]:
  """Returns the Pi provider name and its `models.json` entry.

  Returns:
    A tuple of `(provider_name, provider_config)`.
  """
  if os.environ.get("ANTHROPIC_BASE_URL"):
    return "anthropic", {
        "baseUrl": os.environ["ANTHROPIC_BASE_URL"],
        "api": "anthropic-messages",
        "apiKey": "$ANTHROPIC_API_KEY",
        "compat": COMPAT,
    }
  if os.environ.get("GOOGLE_GEMINI_BASE_URL"):
    return "google", {
        "baseUrl": os.environ["GOOGLE_GEMINI_BASE_URL"] + "/v1beta",
        "api": "google-generative-ai",
        "apiKey": "$GEMINI_API_KEY",
    }
  return "model", {
      "baseUrl": os.environ["MODEL_BASE_URL"],
      "api": "openai-completions",
      "apiKey": "$MODEL_API_KEY",
  }


def in_catalog(name: str, model: str, env: dict[str, str]) -> bool:
  """Checks whether Pi's built-in model catalog recognizes `model`.

  If the probe hangs beyond `CATALOG_TIMEOUT_SEC` or fails, returns `False` so
  the model is configured explicitly with `UNKNOWN_MODEL` limits.

  Args:
    name: Provider name (`anthropic`, `google`, or `model`).
    model: Model identifier string.
    env: Subprocess environment variables for the Pi CLI probe.

  Returns:
    `True` if `(name, model)` appears in `pi --list-models`, else `False`.
  """
  try:
    out = subprocess.run(
        [PI, "--offline", "--list-models", model],
        env=env,
        capture_output=True,
        text=True,
        timeout=CATALOG_TIMEOUT_SEC,
        check=False,
    ).stdout
  except (subprocess.TimeoutExpired, OSError):
    return False
  return any(line.split()[:2] == [name, model] for line in out.splitlines())


def configure(
    agent_dir: pathlib.Path,
    relay: taskbridge.Relay,
    session: taskbridge.Session,
    env: dict[str, str],
) -> tuple[str, str]:
  """Writes Pi's model, settings, and MCP configuration files for a task.

  Args:
    agent_dir: Directory where Pi reads its configuration files.
    relay: Local HTTP relay for the task container and its MCP servers.
    session: Active task session.
    env: Environment dictionary passed to Pi subprocesses.

  Returns:
    A tuple of `(provider_name, model_name)`.
  """
  model = os.environ["MODEL_NAME"]
  name, config = provider()
  models = agent_dir / "models.json"
  # `pi --list-models` reads the provider here
  models.write_text(json.dumps({"providers": {name: config}}))
  if not in_catalog(name, model, env):
    config["models"] = [{"id": model, "name": model, **UNKNOWN_MODEL}]
    models.write_text(json.dumps({"providers": {name: config}}))
  settings = {
      "defaultProjectTrust": "never",
      "quietStartup": True,
      "cacheWarming": "off",
      "retry": {"maxRetries": 6, "maxAgentDelayMs": 60000},
  }
  (agent_dir / "settings.json").write_text(json.dumps(settings))
  servers = {
      s["name"]: {"url": relay.mcp_url(s["name"]), "timeout": 300}
      for s in session.mcp_servers
  }
  (agent_dir / "mcp.json").write_text(json.dumps({"mcpServers": servers}))
  return name, model


class Run:
  """Tracks JSON stream events from a single Pi subprocess run."""

  def __init__(self, session: taskbridge.Session, model: str):
    self.session, self.model, self.replies = session, model, 0

  async def on_event(self, event: dict[str, Any]) -> None:
    """Processes a parsed JSON event from Pi, updating final message and usage.

    Args:
      event: Decoded JSON event dictionary from Pi's stdout stream.
    """
    kind, message = event.get("type"), event.get("message") or {}
    if kind == "message_end" and message.get("role") == "assistant":
      self.replies += 1
      text = "\n".join(
          b.get("text", "")
          for b in message.get("content") or []
          if b.get("type") == "text"
      )
      if text.strip():
        self.session.final_message = text.strip()
      if message.get("stopReason") == "error":
        await self.session.log(
            f"pi: model error: {message.get('errorMessage')}"
        )
      # input_tokens counts cached prompt tokens too
      u = message.get("usage") or {}
      await self.session.usage(
          self.model,
          input_tokens=u.get("input", 0)
          + u.get("cacheRead", 0)
          + u.get("cacheWrite", 0),
          output_tokens=u.get("output", 0),
          cache_read_tokens=u.get("cacheRead", 0),
      )
    elif kind == "tool_execution_start":
      await self.session.log(
          f"pi: {event.get('toolName')} {json.dumps(event.get('args'))[:300]}"
      )
    elif kind in ("auto_retry_start", "compaction_start"):
      await self.session.log(f"pi: {kind} {json.dumps(event)[:300]}")

  async def on_line(self, line: bytes) -> None:
    """Parses a raw stdout line from Pi as JSON and forwards it to `on_event`.

    Args:
      line: Raw line bytes emitted by Pi.
    """
    try:
      event = json.loads(line)
    except ValueError:
      return
    if isinstance(event, dict):
      await self.on_event(event)


async def solve(session: taskbridge.Session) -> str:
  """Runs Pi on a single task and returns the final response.

  Creates an isolated temporary agent home, configures tools and MCP servers to
  communicate through `taskbridge.Relay`, and feeds the task instruction on
  standard input.

  Args:
    session: Active task session.

  Returns:
    The final message produced by Pi.

  Raises:
    RuntimeError: If Pi exits before the model produces any assistant reply.
  """
  with tempfile.TemporaryDirectory(
      prefix="pi-",
      dir=os.environ.get("HOME") or None,
      ignore_cleanup_errors=True,
  ) as scratch:
    agent_dir, work = (
        pathlib.Path(scratch) / "agent",
        pathlib.Path(scratch) / "work",
    )
    agent_dir.mkdir()
    work.mkdir()
    async with taskbridge.Relay(session) as relay:
      env = relay.env()
      env.update(
          PI_CODING_AGENT_DIR=str(agent_dir),
          PI_OFFLINE="1",
          PI_SKIP_VERSION_CHECK="1",
          PI_TELEMETRY="0",
          NODE_NO_WARNINGS="1",
          TASK_WORKDIR=session.workdir,
      )
      name, model = await asyncio.to_thread(
          configure, agent_dir, relay, session, env
      )
      argv = [
          PI,
          "--print",
          "--mode",
          "json",
          "--no-session",
          "-nc",
          "-ns",
          "-np",
          "-na",
          "-e",
          str(HERE / "task-tools.ts"),
          "--provider",
          name,
          "--model",
          model,
          "--thinking",
          THINKING,
          "--append-system-prompt",
          NOTE.format(workdir=session.workdir),
      ]
      remaining = session.time_left()
      # Reserve ~30% of the budget for an independent verify-and-fix pass;
      # on short tasks keep the plain safety margin instead.
      reserve = STOP_BEFORE_SEC
      if remaining and remaining > 1800:
        reserve = max(STOP_BEFORE_SEC, int(remaining * 0.30))
      run = Run(session, model)
      done = await taskbridge.run_process(
          argv,
          session,
          env=env,
          cwd=str(work),
          on_line=run.on_line,
          stdin=session.instruction.encode(),
          stop_before_sec=reserve,
          log_prefix="pi: ",
      )
      if not run.replies:
        # One retry: a transient model/endpoint failure should not zero
        # the task. The retry gets whatever time is left.
        await session.log("pi: no reply from first run; retrying once")
        run = Run(session, model)
        done = await taskbridge.run_process(
            argv,
            session,
            env=env,
            cwd=str(work),
            on_line=run.on_line,
            stdin=session.instruction.encode(),
            stop_before_sec=STOP_BEFORE_SEC,
            log_prefix="pi-retry: ",
        )
      elif reserve > STOP_BEFORE_SEC:
        left = session.time_left()
        if left and left > 600:
          await session.log(
              f"pi: verify-and-fix pass with {int(left)}s left"
          )
          verify_argv = [
              *argv[:-1],
              VERIFY_NOTE.format(workdir=session.workdir),
          ]
          summary = session.final_message or "(no summary)"
          prompt = (
              f"{session.instruction}\n\n---\nThe previous engineer"
              f" reported:\n{summary}\n\nCheck and fix as instructed."
          )
          vrun = Run(session, model)
          await taskbridge.run_process(
              verify_argv,
              session,
              env=env,
              cwd=str(work),
              on_line=vrun.on_line,
              stdin=prompt.encode(),
              stop_before_sec=STOP_BEFORE_SEC,
              log_prefix="pi-verify: ",
          )
  if not run.replies:
    raise RuntimeError(
        f"pi exited with {done.code} before the model answered:"
        f" {done.stderr[-2000:]}"
    )
  return session.final_message or "(pi stopped without a final message)"
